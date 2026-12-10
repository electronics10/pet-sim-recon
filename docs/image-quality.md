# Image-quality metrics

"Recovery coefficient" means different things in different papers. This document defines each number we report, under
its own name, with its source. All of them are computed on the NEMA NU 4-2008 image-quality phantom unless stated.

## The phantom and its regions

The NEMA NU 4 image-quality phantom is a 30 mm-diameter cylinder in three axial sections (scanner-centered frame,
`docs/coordinate-frame.md`):

| Section | z (mm) | Contents |
| --- | --- | --- |
| Rods | −25 to −5 | Solid PMMA with five fillable rods, 1–5 mm in diameter, 7 mm from the axis |
| Uniform | −5 to 10 | Activity everywhere |
| Cold inserts | 10 to 25 | Activity around two cold cylinders, one of water and one of air |

The regions we measure in:

| Region | Size |
| --- | --- |
| Uniform VOI | cylinder, 22.5 mm diameter, central 10 mm of the uniform section |
| Rod ROI (NEMA) | circle twice the rod's diameter, on the central 10 mm of the rods, averaged along z |
| Rod core (ours) | circle of radius d/2 − 0.5 mm, central 10 mm |
| Cold-insert VOI | cylinder, 4 mm diameter, central 7.5 mm of the insert |

*Assumption:* the NEMA sizes in this table come from the prototype's code and common usage. We have not checked them
against the text of NEMA NU 4-2008.

Boundaries are inclusive: a voxel whose center lies exactly on a boundary counts as inside. On a 1 mm grid with an
odd number of slices (the talk's 149), the section boundaries fall on voxel centers, so the rods' "central 10 mm"
is 11 slices, and the later-painted section owns each boundary slice (`phantoms.nema_iq_phantom`).

## Noise: %STD

    %STD = 100 × SD / mean, over the voxels of the uniform VOI

It measures voxel-to-voxel noise in one image. Lower is better. It is not the spread between realizations, which we
report as ± SD over an ensemble (`docs/map-em.md`).

### Noise across realizations

    ensemble noise = 100 × √(mean over the VOI of each voxel's variance across realizations) / mean over the VOI

%STD counts everything that varies across one image's VOI, including fixed structure: spill-out from nearby objects,
rings, smooth non-uniformity. Structure is the same in every realization, so the spread across realizations sees
noise only. Realizations thinned from one run share a fraction p of their variance (`docs/map-em.md`), so the
variance is divided by 1 − p. Where an ensemble exists, this is our noise axis (`image_quality.ensemble_noise_pct`).

The difference matters. In the warm-spheres background at quadratic β̃ = 1, %STD is 6.3 % but the noise across
realizations is 3.2 %. With Bowsher at β̃ = 1, %STD calls the hidden layer noisier than the visible one (7.6 % against
4.8 %); across realizations it is 4.3 % against 4.8 %. The hidden spheres' blurred halos reach the background VOI.

## Recovery of a hot object

### RC_mean: partial-volume recovery (our primary measure)

    RC_mean = mean in the rod core / true activity concentration

This is the original meaning of "recovery coefficient" (Hoffman, Huang & Phelps 1979). Limited resolution spreads a
small object's activity into its surroundings, so the object looks less concentrated than it is: the partial-volume
effect. RC_mean against object size is the recovery curve used for partial-volume correction.

- 1 is correct. Below 1 is lost contrast; above 1 is overshoot (ringing, `docs/map-em.md`).
- A mean over many voxels averages the noise away, so RC_mean measures bias, not noise.
- The core stays 0.5 mm inside the rod's edge, so voxels cut by the edge are left out.
- It needs the true activity. In simulation we know it. On real data, use the measured concentration of the filling
  solution.

### RC_NEMA: the NEMA NU 4-2008 recovery coefficient

    RC_NEMA = max over the rod ROI of the 10 mm-averaged image / mean of the uniform VOI

The standard averages the central 10 mm of the rods along z, finds the pixel with the largest average, and takes the
mean along the axial line profile through it (Harteveld et al. 2011). That is the same as the maximum of the averaged
image.

Two biases, both in the direction of a larger RC:

- **The maximum rises with noise** (Hallen et al. 2020). Only the pixels at the rod's level compete for the maximum;
  the cold PMMA around the rod never wins. With independent noise of SD σ per voxel, averaging S slices leaves
  σ/√S, and the largest of the n rod pixels sits about E[max of n standard normals] × σ/√S above their mean. For the
  3 mm rod on 1 mm voxels, n = 7 and E[max] = 1.35: at 20 % noise over 10 slices, +8.5 % (`tests/test_image_quality.py`
  measures +8.4 %). Reconstructed noise is correlated between neighboring voxels and slices, so on reconstructions
  this is only a rough guide. Unfiltered MLEM at 23 iterations (realization 0, 19.4 % noise) gives RC_NEMA = 1.19
  against RC_mean = 1.05.
- **The denominator is a measured mean.** For the uniform priors it rises by edge ringing (`docs/map-em.md`, issue #25),
  which lowers RC_NEMA instead.

We report RC_NEMA only to compare with published NEMA results. Its standard deviation, as the standard defines it,
propagates the profile's SD and the uniform %STD; Hallen et al. note that this is not the SD of a maximum.

### CRC: contrast recovery (NEMA NU 2)

For a hot object in a warm background:

    CRC = (C_H / C_B − 1) / (a_H / a_B − 1)

C is the measured mean, a the true concentration, H the hot object and B the background (SNMMI phantom-report guide;
arXiv 2402.06742). It is the background-subtracted contrast, rescaled by how well the background itself came out:

    CRC = (C_H − C_B) / (a_H − a_B) × a_B / C_B

**Example.** a_H = 4, a_B = 1; measured C_H = 3.0, C_B = 1.1.
RC_mean = 3.0 / 4 = 0.75. CRC = (3.0 / 1.1 − 1) / (4 − 1) = 1.727 / 3 = 0.576.
Check: (3.0 − 1.1) / 3 × 1 / 1.1 = 0.633 / 1.1 = 0.576.

CRC asks "how much of the contrast against the surroundings survives", which is what a reader sees. RC_mean asks "is
the number right". They differ when the background is biased.

**It does not apply to the NU 4 rods**: they sit in cold PMMA, so a_B = 0 and a_H / a_B is undefined. CRC needs a
phantom with hot objects in a warm background, which is also how lesions look in real tissue.

## Cold objects: spill-over ratio

    SOR = mean in the cold-insert VOI / mean of the uniform VOI

0 is correct (NEMA NU 4). NEMA NU 2 reports the same thing as a cold contrast, Q_C = 1 − C_C / C_B. Like RC_NEMA, SOR
divides by a measured mean, so edge ringing in the uniform region lowers it slightly for the uniform priors.

## The warm-spheres phantom: contrast recovery in a warm background

CRC needs a warm background, which NU 4 lacks, so we use our own small-animal phantom (`phantoms.py`,
`warm_spheres_phantom`): a water cylinder of radius 20 mm, z = −24.5 to 24.5 mm, in a 3 mm PMMA shell, at background
activity a_B, with three layers.

| Layer | z (mm) | Contents |
| --- | --- | --- |
| Visible | −12.5 | Spheres of 2, 3, 4, 5, 6 mm at 4 a_B (NEMA NU 2-2018 contrast), shown in the MR image |
| MR-only | −2.5 to 2.5 | A disk of radius 6 mm with MR contrast and no PET contrast |
| Hidden | +12.5 | The same spheres, invisible in the MR image |

- **The visible and hidden layers are a matched pair:** the PET truth is mirror-symmetric in z, so only the MR
  tells them apart. Their difference is the MR's contribution.
- **The MR-only disk** tests whether MR guidance invents a PET edge: its PET mean over the mean of the ring around
  it (radius 8–12 mm, same slices) should be 1.
- **Radius 20 mm** keeps the spheres (out to 11.25 mm) clear of the edge ringing of the uniform priors, 3–6 mm
  inside the edge (`docs/map-em.md`).
- **Spheres are painted by volume fraction:** a voxel cut by a sphere gets a_B + f (a_H − a_B), with f the fraction
  of its volume inside, so each sphere holds exactly its activity. On 1 mm voxels the center rule would give the
  2 and 3 mm spheres the same 8 voxels. *Approximation:* MCGPU-PET emits uniformly within a voxel (kernel lines
  685–692), so inside a cut voxel the sphere's share is spread over the whole voxel: at most one voxel, 1 mm.
- **Regions.** A sphere's VOI is the voxels whose centers lie inside it (NU 2 uses the physical diameter). Its
  background VOI is the warm voxels within 3 mm of the layer, inside radius 13 mm, at least 2 mm from every sphere.
- **True values over the same VOIs.** Voxels cut by a sphere's surface hold mixed values, so even the true image
  averages below a_H over a sphere's VOI, by an amount that depends on how the sphere sits on the grid (CRC 0.52
  to 0.99 for the true image). CRC and RC_mean therefore use the true image's means over the same VOIs as a_H and
  a_B: the true image scores exactly 1, and only blur and noise lower the result.
- **In a warm background, CRC is the measure, not RC_mean.** Blur pulls a small sphere toward the background, not
  toward 0, so RC_mean cannot fall below about a_B / a_H and is not monotonic in size: after a 2 mm-FWHM blur it is
  0.60 for the 2 mm sphere and 0.59 for the 3 mm one, while CRC rises steadily from 0.35 to 0.75.
- **Spill-out reaches the background VOI.** After a 2 mm-FWHM blur, the background reads 0.2 % high (1.3 % at
  3 mm): the spheres' activity spreads past the 2 mm margin. It lowers CRC slightly; a wider margin would leave
  little background between the spheres.
- **The MR image** shows water 1.0, PMMA 0.35, air 0, visible spheres and the disk at 0.6 (an assumption: any clear
  contrast will do).

## What we report

| Name | Formula | Use |
| --- | --- | --- |
| `ensemble_noise_pct` | RMS over the VOI of the SD across realizations / mean | Noise axis when realizations exist |
| `pct_std` | SD / mean over one image's VOI | Noise within one image; NEMA's noise axis |
| `rc_mean` | rod-core mean / true | Primary recovery measure: bias |
| `rc_nema` | max of the 10 mm-averaged ROI / uniform mean | Only to compare with published NEMA results |
| `sor` | cold-insert mean / uniform mean | Spill-over, NEMA NU 4 |
| `crc` | NU 2 form | Hot objects in a warm background: the warm-spheres phantom |

Methods are compared at equal noise. Each method's settings trace a curve; `value_at_noise` reads it at the target
by linear interpolation between neighboring settings. Values are means and SDs over the noise realizations.

## Not yet checked

- The NEMA NU 4 ROI and VOI sizes above, against the standard's text.
- The exact %STD formula for RC_NEMA in the standard.

## References

- Hoffman, Huang & Phelps, J Comput Assist Tomogr 3(3):299–308, 1979.
- NEMA NU 4-2008, Performance Measurements of Small Animal Positron Emission Tomographs.
- Harteveld et al., J Nucl Med 52(10):1646–1653, 2011.
- Hallen, Schug & Schulz, EJNMMI Phys 7:12, 2020.
- SNMMI, "Understanding your NEMA IQ phantom report", v1.0.
