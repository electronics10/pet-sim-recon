"""Simulate the warm-spheres phantom with MCGPU-PET at full dose (issue #29, docs/image-quality.md).

Usage: pixi run python scripts/simulate_warm_spheres.py OUTPUT_DIR [SEED]
"""

import sys
from pathlib import Path

from pet_sim_recon.acquisition import F18_MEAN_LIFE_S, AcquisitionSettings
from pet_sim_recon.image_grid import ImageGrid
from pet_sim_recon.mcgpu.input_file import SinogramSettings
from pet_sim_recon.mcgpu.runner import run_simulation
from pet_sim_recon.phantoms import warm_spheres_phantom
from pet_sim_recon.scanner import Scanner

# The same scanner, sinogram, acquisition and grid as the NU 4 run of the talk.
SCANNER = Scanner(radius_mm=52.5, axial_fov_mm=150.0, num_rings=75, num_crystals_per_ring=320)
SINOGRAM = SinogramSettings(num_angular_bins=160, num_radial_bins=193, num_axial_slices=149, max_ring_difference=74, span=1)
ACQUISITION = AcquisitionSettings(100.0, F18_MEAN_LIFE_S, 0.15, 358.0, 664.0)
GRID = ImageGrid(num_voxels_zyx=(149, 80, 80), voxel_size_mm_zyx=(1.0, 1.0, 1.0))  # slices on the sinogram planes
# The model predicts 2.2e7 trues in 100 s at 7 kBq/mL, like the NU 4 run's 2.25e7.
BACKGROUND_BQ_PER_ML = 7000.0


def main(output_dir: Path, seed: int) -> None:
    phantom = warm_spheres_phantom(GRID, BACKGROUND_BQ_PER_ML)
    run_simulation(output_dir, phantom.voxel_object, SCANNER, SINOGRAM, ACQUISITION, random_seed=seed)
    print("simulated", output_dir)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20261124)
    