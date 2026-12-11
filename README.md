# pet-sim-recon

A toolkit for simulating PET scans by Monte Carlo, and for reconstructing images from them. You describe an object
(which material, how dense, and how much radioactivity is in each voxel) and a scanner. The toolkit simulates the scan
and reconstructs the image in Bq/mL, with no fitted constants.

The Monte Carlo simulation is done by [MCGPU-PET](https://github.com/DIDSR/MCGPU-PET) (Herraiz et al., Comput. Phys.
Commun. 295 (2024) 109008, doi:10.1016/j.cpc.2023.109008). It was developed at the US FDA and is in the public domain
(17 U.S.C. §105; CC0 1.0). The toolkit downloads and builds it; it doesn't ship or modify it.

## What works now

- **Simulation:** run MCGPU-PET on a voxel object. You get the true and the scattered coincidences as separate
  sinograms, and every run records all of its inputs.
- **Sinograms:** read them in the simulator's exact bin order, and add each plane to its mirror plane.
- **Scanner model:** forward and back projection (Joseph's method, on the GPU), each line's sensitivity from geometry,
  and attenuation.
- **Counts:** lower the count level by binomial thinning.
- **Reconstruction:** MLEM with scatter as an additive term, and MAP-EM with a quadratic penalty, the relative
  difference prior (RDP), and an MR-guided penalty (Bowsher).
- **Phantoms and metrics:** the NEMA NU 4 image-quality phantom, a warm-background phantom with hot spheres, a
  simulated MR image, and recovery, contrast-recovery, spill-over and noise measures.

## Planned

- **Datasets:** many random objects drawn from user-set ranges (ellipsoids and elliptic cylinders, optionally inside a
  larger body that also has activity). Generation resumes after a crash, and every run can be rebuilt exactly from its
  recorded object list and seed.
- **Sinogram tools:** rebinning (SSRB, FORE) and arc correction, for analytic methods.
- **Count tools:** Poisson splitting into two independent halves.
- **Scatter estimation:** SSS (single scatter simulation).
- **Real images:** read the scanner's DICOM images (PET and MR), place them on the simulation grid, and
  forward-project them into synthetic raw data.
- **Real raw data:** the scanner operator agreed to provide list-mode data from the 2026-11-02 phantom session (record
  in `experiments/2026-11-02-phantom-pilot/` of [mr-pet-synergy](https://github.com/electronics10/mr-pet-synergy) and
  [deep-scatter-pet](https://github.com/electronics10/deep-scatter-pet)). Using it needs the file format,
  normalization data and the detector geometry. The real detector (monolithic LYSO blocks with depth of interaction)
  differs from the simulated discrete-crystal stand-in, so real data need their own scanner model. The design must
  leave room for this.

## What you need

- **Linux (x86-64) with an NVIDIA GPU**, and its driver already installed: `nvidia-smi` should list your GPU and a
  CUDA version of 12 or higher. On Windows, use WSL2 (Ubuntu): the Windows NVIDIA driver already gives WSL the GPU,
  so install no NVIDIA driver or CUDA package inside WSL.
- **GPU memory:** a few GB for small scanners; about 9 GB to reconstruct on the full 75-ring scanner of the examples
  (`docs/projector.md`).
- **`git`**, to download the code.
- **[pixi](https://pixi.sh)**, which installs everything else for you: Python, every Python package, and the CUDA
  compiler that builds the simulator. No `sudo` is needed.

Tested on a TITAN RTX (24 GB) and a GTX 1080 Ti (11 GB) under Ubuntu, and on an RTX 5070 Ti (16 GB) under WSL2.

## Installation

```bash
# 1. pixi; then open a new terminal so that `pixi` is found
curl -fsSL https://pixi.sh/install.sh | bash

# 2. The code and its environment: Python, the packages, and the CUDA compiler (about 4 GB on disk)
git clone https://github.com/electronics10/pet-sim-recon.git
cd pet-sim-recon
pixi install

# 3. The simulator, compiled for your GPU (docs/mcgpu-build.md)
pixi run build-mcgpu

# 4. Check that everything works: about 2 minutes, including two short simulations
pixi run test
```

Run every later command from the `pet-sim-recon` folder, through `pixi run` (for example `pixi run python ...`).
`pixi run` also tells cupy where CUDA is. Without it, the GPU code stops with "Failed to find CUDA headers".
Recent versions of pixi warn that "the `platform` field is deprecated". The warning is harmless: we keep `platform`
because older versions of pixi don't understand its replacement.

## Quick start: simulate and reconstruct a water cylinder

Save this as `quickstart.py` in the `pet-sim-recon` folder, and run it with `pixi run python quickstart.py`. It takes a
few seconds.

```python
from pathlib import Path

import cupy
import numpy as np

from pet_sim_recon.acquisition import F18_MEAN_LIFE_S, AcquisitionSettings
from pet_sim_recon.image_grid import ImageGrid
from pet_sim_recon.mcgpu.input_file import SinogramSettings
from pet_sim_recon.mcgpu.materials import attenuation_map_per_mm
from pet_sim_recon.mcgpu.output_files import read_sinograms
from pet_sim_recon.mcgpu.runner import run_simulation
from pet_sim_recon.mcgpu.sinogram_layout import sum_mirror_planes, summed_bin_lines
from pet_sim_recon.recon.mlem import mlem
from pet_sim_recon.recon.projector import Projector
from pet_sim_recon.recon.system_model import attenuation_factors, line_sensitivity
from pet_sim_recon.scanner import Scanner
from pet_sim_recon.voxel_object import VoxelObject

# 1. The scanner, the sinogram, the scan, and the voxel grid. Lengths in mm, energies in keV.
scanner = Scanner(radius_mm=52.5, axial_fov_mm=30.0, num_rings=15, num_crystals_per_ring=320)
sinogram = SinogramSettings(num_angular_bins=160, num_radial_bins=193, num_axial_slices=29,
                            max_ring_difference=14, span=1)
acquisition = AcquisitionSettings(acquisition_time_s=10.0, isotope_mean_life_s=F18_MEAN_LIFE_S,
                                  energy_resolution_fwhm=0.15, energy_window_low_keV=358.0,
                                  energy_window_high_keV=664.0)
grid = ImageGrid(num_voxels_zyx=(15, 36, 36), voxel_size_mm_zyx=(2.0, 2.0, 2.0))

# 2. The object: a water cylinder of radius 25 mm holding 10 kBq/mL, in air.
z_mm, y_mm, x_mm = np.meshgrid(*grid.voxel_centers_mm_zyx(), indexing="ij")
inside = x_mm**2 + y_mm**2 <= 25.0**2
cylinder = VoxelObject(
    grid,
    material_id=np.where(inside, 2, 1),  # 1 = air, 2 = water, as in material_names
    density_g_per_cm3=np.where(inside, 1.0, 0.0012),
    activity_Bq_per_mL=np.where(inside, 1e4, 0.0),
    material_names=("air", "water"),
)

# 3. Simulate. The folder must not exist yet: a run is never overwritten.
run_dir = run_simulation(Path("data/runs/quickstart-cylinder"), cylinder, scanner, sinogram, acquisition,
                         random_seed=1)

# 4. Read the trues and scatter sinograms, and add each plane to its mirror plane (docs/sinogram-layout.md).
trues, scatter = (sum_mirror_planes(counts, scanner, sinogram)[0] for counts in read_sinograms(run_dir))

# 5. The system model: line integrals, each line's sensitivity, and attenuation (docs/projector.md).
projector = Projector(summed_bin_lines(scanner, sinogram), grid, xp=cupy)
line_factors = line_sensitivity(projector.start_mm_zyx, projector.end_mm_zyx, scanner, acquisition)
line_factors = line_factors * attenuation_factors(projector, attenuation_map_per_mm(cylinder, run_dir / "materials"))

# 6. Reconstruct trues + scatter with MLEM. The simulator's own scatter sinogram serves as the known
#    scatter: an idealization, since scatter estimation isn't implemented yet (docs/mlem.md).
image = mlem(projector, trues + scatter, line_factors, background=cupy.asarray(scatter, dtype=cupy.float32),
             num_iterations=30)
print(f"{trues.sum():,} trues, {scatter.sum():,} scattered")
print(f"mean activity in the center: {float(image[5:10, 13:23, 13:23].mean()):.0f} Bq/mL (true: 10000)")
```

It prints about 560,000 trues and 77,000 scattered coincidences, and a mean activity of about 10,000 Bq/mL. The run
folder, `data/runs/quickstart-cylinder/`, holds the simulator's input files, its log and its sinograms. To run it
again, change the folder name or the seed.

A full study, from simulation to the comparison of methods, is in `scripts/` (`simulate_warm_spheres.py`,
`reconstruct_warm_spheres.py`, `summarize_warm_spheres.py`).

## Where to read next

| Document | What it explains |
| --- | --- |
| `docs/coordinate-frame.md` | Axes, units, and where every voxel, crystal and ring sits |
| `docs/mcgpu-build.md` | Building the simulator, and checking a build on a new GPU |
| `docs/mcgpu-simulation.md` | What a run writes, and the simulator's physics approximations |
| `docs/materials.md` | Which materials exist, and how to add one |
| `docs/sinogram-layout.md` | What each sinogram bin means |
| `docs/projector.md` | The system model: line integrals, sensitivity, attenuation, GPU memory |
| `docs/mlem.md` | MLEM, derived from the Poisson model |
| `docs/map-em.md` | MAP-EM, the penalties, and results |
| `docs/image-quality.md` | The phantoms and the metrics |

## Open questions

1. ~~How to ship MCGPU-PET in a public repository.~~ Resolved: the toolkit builds it from pinned upstream sources
   for the local GPU (`docs/mcgpu-build.md`), and MCGPU-PET is public domain (CC0 1.0).
2. Which metrics belong here and which stay study-specific.
3. Whether convolution subtraction is needed (depends on
   [deep-scatter-pet](https://github.com/electronics10/deep-scatter-pet) open question 1).
4. Where the MR-like image generator lives: here, or in [mr-pet-synergy](https://github.com/electronics10/mr-pet-synergy).
5. How real list-mode data would enter: a reader for the Bruker list-mode format, and a scanner model for the real
   detector geometry, separate from the simulated one.

## Note for developers

This is mainly a scientific research project. There is no clear-cut goal, and every design decision may change as we
learn what to expect.

The toolkit will be used by [deep-scatter-pet](https://github.com/electronics10/deep-scatter-pet) and
[mr-pet-synergy](https://github.com/electronics10/mr-pet-synergy), my downstream research projects; any future
simulated-PET study can use it too. It replaces my earlier prototypes, whose code may be migrated after review:

- [mcgpu-pet-wrapper](https://github.com/electronics10/mcgpu-pet-wrapper)
- [mcgpu-recon](https://github.com/electronics10/mcgpu-recon)
- [pet-sim-gen](https://github.com/electronics10/pet-sim-gen)
- [pet-scatter-correction](https://github.com/electronics10/pet-scatter-correction)

How the code is developed (chunks, issues, the whiteboard): `AGENTS.md`.
