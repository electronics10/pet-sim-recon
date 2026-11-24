"""Reconstruct the warm-spheres run at 10 % dose with MLEM + Gaussian, quadratic, RDP and Bowsher (issue #29).

Usage: pixi run python scripts/reconstruct_warm_spheres.py RUN_DIR OUTPUT_DIR SEED
One noise realization per call, thinned with SEED. Writes OUTPUT_DIR/seed-SEED/: metrics.json, images.npz, mr.npy.
"""

import json
import sys
from pathlib import Path

import cupy as xp
import numpy as np
from scipy.ndimage import gaussian_filter

from pet_sim_recon.acquisition import AcquisitionSettings
from pet_sim_recon.image_quality import warm_spheres_metrics
from pet_sim_recon.mcgpu.materials import attenuation_map_per_mm
from pet_sim_recon.mcgpu.output_files import read_run_settings, read_sinograms
from pet_sim_recon.mcgpu.sinogram_layout import sum_mirror_planes, summed_bin_lines
from pet_sim_recon.mcgpu.vox_file import read_vox
from pet_sim_recon.mr_surrogate import FWHM_PER_SIGMA, WARM_SPHERES_MR_INTENSITIES, mr_surrogate
from pet_sim_recon.phantoms import MATERIAL_NAMES, warm_spheres_phantom
from pet_sim_recon.recon.counts import binomial_thin
from pet_sim_recon.recon.map_em import map_em
from pet_sim_recon.recon.mlem import mlem, sensitivity_image
from pet_sim_recon.recon.priors import (
    QuadraticPenalty,
    RelativeDifferencePenalty,
    bowsher_weights,
    reference_beta,
    uniform_weights,
)
from pet_sim_recon.recon.projector import Projector
from pet_sim_recon.recon.system_model import attenuation_factors, line_sensitivity

BACKGROUND_BQ_PER_ML = 7000.0  # as in scripts/simulate_warm_spheres.py; checked against the run's phantom below
DOSE = 0.1
MLEM_ITERATIONS = (23, 50, 100)  # each post-filtered; small spheres keep gaining contrast up to about 100
MAP_START_ITERATIONS = 23  # MAP starts from this MLEM image
MAP_ITERATIONS = 300  # more, from the MLEM image; Bowsher's MR-visible spheres need it (60 is enough for the others)
FWHMS_MM = (0, 1, 2, 3, 4, 5, 6)
RELATIVE_BETAS = (0.01, 0.03, 0.1, 0.3, 1.0)
BOWSHER_NEIGHBORS = 6
# The MR as in the talk: blur sigma 0.5 mm, SNR 30, one MR image for every realization.
MR_BLUR_FWHM_MM = 0.5 * FWHM_PER_SIGMA
MR_SNR = 30.0
MR_SEED = 0


def main(run_dir: Path, output_dir: Path, seed: int) -> None:
    output_dir = output_dir / f"seed-{seed}"
    output_dir.mkdir(parents=True)  # refuses to overwrite an earlier realization
    scanner, sinogram = read_run_settings(run_dir)
    acquisition = AcquisitionSettings(**json.loads((run_dir / "settings.json").read_text())["acquisition"])
    voxel_object = read_vox(run_dir / "object.vox.gz", MATERIAL_NAMES)
    grid = voxel_object.grid
    phantom = warm_spheres_phantom(grid, BACKGROUND_BQ_PER_ML)
    # The metrics' truth must be the phantom the simulator read (the .vox file keeps 6 significant digits).
    if not np.allclose(phantom.voxel_object.activity_Bq_per_mL, voxel_object.activity_Bq_per_mL, rtol=1e-5, atol=0):
        raise ValueError(f"{run_dir} was not simulated from warm_spheres_phantom at {BACKGROUND_BQ_PER_ML} Bq/mL")

    trues, scatter = (sum_mirror_planes(counts, scanner, sinogram)[0] for counts in read_sinograms(run_dir))
    rng = np.random.default_rng(seed)
    measured = binomial_thin(trues, DOSE, rng) + binomial_thin(scatter, DOSE, rng)
    # Scatter enters as a known background (an oracle): the full-dose scatter, scaled to the dose.
    background = xp.asarray(DOSE * scatter, dtype=xp.float32)
    print(f"seed {seed}: {measured.sum()} counts", flush=True)

    projector = Projector(summed_bin_lines(scanner, sinogram), grid, xp=xp)
    # The sinogram holds 10 % of the counts, so the model is scaled by DOSE and the image stays in Bq/mL.
    line_factors = DOSE * line_sensitivity(projector.start_mm_zyx, projector.end_mm_zyx, scanner, acquisition)
    attenuation_per_mm = attenuation_map_per_mm(voxel_object, run_dir / "materials")
    line_factors = line_factors * attenuation_factors(projector, attenuation_per_mm)
    sensitivity = sensitivity_image(projector, line_factors)

    mr = mr_surrogate(phantom.label_id, phantom.label_names, WARM_SPHERES_MR_INTENSITIES, grid, MR_BLUR_FWHM_MM,
                      MR_SNR, np.random.default_rng(MR_SEED))
    np.save(output_dir / "mr.npy", mr.astype(np.float32))
    penalties = {
        "Quadratic": QuadraticPenalty(uniform_weights(grid, xp=xp)),
        "RDP": RelativeDifferencePenalty(uniform_weights(grid, xp=xp)),
        "Bowsher": QuadraticPenalty(bowsher_weights(mr, BOWSHER_NEIGHBORS, grid, xp=xp)),
    }

    records, images = [], {}

    def record(method, setting, image):
        records.append({"method": method, "setting": setting, **warm_spheres_metrics(image, phantom)})
        images[f"{method}|{setting:g}"] = image.astype(np.float32)
        (output_dir / "metrics.json").write_text(json.dumps(records, indent=1))
        np.savez_compressed(output_dir / "images.npz", **images)
        m = records[-1]
        print(f"{method:>15} {setting:<5g} noise {m['pct_std_visible']:5.1f} %  background/true "
              f"{m['background_over_true_visible']:.3f}  CRC 3 mm visible {m['crc_visible_3mm']:.2f} "
              f"hidden {m['crc_hidden_3mm']:.2f}  MR-only ratio {m['mr_only_ratio']:.3f}", flush=True)

    mlem_images = {}

    def keep(iteration, image):
        if iteration + 1 in MLEM_ITERATIONS:
            mlem_images[iteration + 1] = xp.asnumpy(image)

    mlem(projector, measured, line_factors, background, num_iterations=max(MLEM_ITERATIONS), on_iteration=keep)
    for num_iterations, mlem_image in mlem_images.items():
        for fwhm_mm in FWHMS_MM:
            sigma_voxels = [fwhm_mm / FWHM_PER_SIGMA / size_mm for size_mm in grid.voxel_size_mm_zyx]
            record(f"MLEM {num_iterations} + Gaussian", fwhm_mm, gaussian_filter(mlem_image, sigma_voxels))

    start = xp.asarray(mlem_images[MAP_START_ITERATIONS])

    for method, penalty in penalties.items():
        beta_0 = reference_beta(penalty, sensitivity, start)
        for relative_beta in RELATIVE_BETAS:
            image = map_em(projector, measured, line_factors, penalty, relative_beta * beta_0, background,
                           num_iterations=MAP_ITERATIONS, initial_image=start)
            record(method, relative_beta, xp.asnumpy(image))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
