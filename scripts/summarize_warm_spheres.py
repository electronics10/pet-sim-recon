"""Summarize the warm-spheres reconstructions over the noise realizations (issue #29, docs/map-em.md).

Usage: pixi run python scripts/summarize_warm_spheres.py RECON_DIR
RECON_DIR is an output folder of reconstruct_warm_spheres.py, inside its run folder. Writes RECON_DIR/summary.json
(per method and setting: the noise across seeds, and mean and SD over seeds of every metric) and
RECON_DIR/matched_noise.json (every metric read off each method's curve at TARGET_NOISE_PCT), and prints the table.
"""

import json
import sys
from pathlib import Path

import numpy as np

from pet_sim_recon.image_quality import ensemble_noise_pct, ensemble_summary, value_at_noise
from pet_sim_recon.mcgpu.vox_file import read_vox
from pet_sim_recon.phantoms import MATERIAL_NAMES, warm_spheres_phantom

BACKGROUND_BQ_PER_ML = 7000.0  # as in reconstruct_warm_spheres.py
DOSE = 0.1  # the keep probability of the thinning: the realizations share this fraction of their variance
# Every curve passes 8 % once. The nearest computed setting is within 1.2 % noise of it for MLEM, quadratic and RDP,
# and within 2.6-3.1 % for Bowsher (2026-12-10 run).
TARGET_NOISE_PCT = 8.0
LAYERS = ("visible", "hidden")
DIAMETERS_MM = (2, 3, 4, 5, 6)


def main(recon_dir: Path) -> None:
    seed_dirs = sorted(recon_dir.glob("seed-*"))
    runs = [json.loads((seed_dir / "metrics.json").read_text()) for seed_dir in seed_dirs]
    images = [np.load(seed_dir / "images.npz") for seed_dir in seed_dirs]
    settings = [(row["method"], row["setting"]) for row in runs[0]]
    if any([(row["method"], row["setting"]) for row in run] != settings for run in runs):
        raise ValueError(f"the seeds in {recon_dir} don't hold the same methods and settings")
    grid = read_vox(recon_dir.parent / "object.vox.gz", MATERIAL_NAMES).grid
    phantom = warm_spheres_phantom(grid, BACKGROUND_BQ_PER_ML)
    background = {layer: phantom.background_voi(layer) for layer in LAYERS}

    summary = {}
    for k, (method, setting) in enumerate(settings):
        key = f"{method}|{setting:g}"
        realizations = [seed_images[key] for seed_images in images]
        noise = {f"ensemble_noise_{layer}": ensemble_noise_pct(realizations, background[layer], shared_fraction=DOSE)
                 for layer in LAYERS}
        per_seed = [{name: run[k][name] for name in run[k] if name not in ("method", "setting")} for run in runs]
        summary[key] = {"method": method, "setting": setting, **noise, **ensemble_summary(per_seed)}

    matched = {}
    for method in dict.fromkeys(method for method, _ in settings):
        rows = [row for row in summary.values() if row["method"] == method]  # in setting order
        noise = {layer: [row[f"ensemble_noise_{layer}"] for row in rows] for layer in LAYERS}
        indices = [k for k, (m, _) in enumerate(settings) if m == method]

        def read(layer, name):
            """Per seed, the metric at the target noise of the layer; then mean and SD over seeds."""
            per_seed = [value_at_noise(noise[layer], [run[k][name] for k in indices], TARGET_NOISE_PCT) for run in runs]
            return {"mean": float(np.mean(per_seed)), "sd": float(np.std(per_seed, ddof=1))}

        matched[method] = {"mr_only_ratio": read("visible", "mr_only_ratio")}  # the disk lies between the layers
        for layer in LAYERS:
            matched[method][f"pct_std_{layer}"] = read(layer, f"pct_std_{layer}")
            matched[method][f"background_over_true_{layer}"] = read(layer, f"background_over_true_{layer}")
            for diameter_mm in DIAMETERS_MM:
                matched[method][f"crc_{layer}_{diameter_mm}mm"] = read(layer, f"crc_{layer}_{diameter_mm}mm")

    (recon_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (recon_dir / "matched_noise.json").write_text(json.dumps(
        {"target_noise_pct": TARGET_NOISE_PCT, "num_seeds": len(runs), "methods": matched}, indent=1))

    print(f"CRC at {TARGET_NOISE_PCT:g} % noise across seeds, mean ± SD over {len(runs)} seeds")
    for layer in LAYERS:
        print(f"\n{layer} layer".ljust(21) + "".join(f"{d} mm".rjust(12) for d in DIAMETERS_MM) + "   spatial %STD")
        for method, metrics in matched.items():
            cells = "".join(f"{metrics[f'crc_{layer}_{d}mm']['mean']:6.2f} ± {metrics[f'crc_{layer}_{d}mm']['sd']:.2f}"
                            for d in DIAMETERS_MM)
            print(f"{method:20s}{cells}   {metrics[f'pct_std_{layer}']['mean']:6.1f}")
    print("\nMR-only ratio (1 = no invented edge)")
    for method, metrics in matched.items():
        print(f"{method:20s}{metrics['mr_only_ratio']['mean']:7.3f} ± {metrics['mr_only_ratio']['sd']:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
