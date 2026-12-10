# MAP-EM: MLEM plus what we believe about images

Code: `recon/map_em.py`, `recon/priors.py`. It starts where `docs/mlem.md` ends.

## Why a penalty

MLEM fits the data, noise included: with more iterations the image gets noisier. MAP-EM adds what we expect of an
image, that neighboring voxels are usually similar, and maximizes

    Φ(x) = L(x) − β R(x),    x ≥ 0

- L is the Poisson log-likelihood of `docs/mlem.md`.
- R is a penalty, large when neighbors differ.
- β sets how much we trust R against the data. β = 0 is MLEM.

(Read as Bayes: exp(−βR) is a prior on images, and x is its maximum a posteriori estimate.) Unlike MLEM, MAP-EM is
meant to run close to convergence: β controls the smoothness, not the number of iterations.

## The penalties

Pairs {j, k} of neighboring voxels (the 26 around each voxel), each with a weight ω_jk ≥ 0:

| Penalty | Term of a pair, with d = x_j − x_k | Behavior |
| --- | --- | --- |
| Quadratic | ½ ω_jk d² | Large differences cost a lot, so edges blur |
| Relative difference (RDP; Nuyts et al. 2002) | ω_jk d² / (x_j + x_k + γ\|d\|) | Grows like d²/(2x) for small d, but never exceeds \|d\|/(1 + γ), so edges cost less; the penalty scales with the local activity |

Uniform weights are ω_jk = (nearest-neighbor distance) / (distance from j to k). We use γ = 2.

## Bowsher's prior: let the MR image choose the neighbors

The idea (Bowsher et al. 2004): smooth a voxel only with voxels that look like it in the MR image.

1. For each voxel j, take its B neighbors with the smallest |m_j − m_k|, with m the MR image. Set w_jk = 1 for them and
   0 for the others. Voxel j may pick k without k picking j.
2. Penalize with those weights: R(x) = ½ Σ_j Σ_k w_jk M(x_j, x_k), where M is the quadratic or relative-difference term.

The weights are computed once, from the MR image, before reconstruction. So R stays an ordinary convex penalty in x, and
every algorithm below applies unchanged.

**Example.** MR along a row of four voxels: 0, 3, 3.5, 10, with B = 1. Voxels 1 and 2 pick each other. Voxel 0 can
only pick 1, and voxel 3 only 2, and neither is picked back.

| Pair | w one way | w other way | ω = average |
| --- | --- | --- | --- |
| (0, 1) | 1 | 0 | ½ |
| (1, 2) | 1 | 1 | 1 |
| (2, 3) | 0 | 1 | ½ |

**Averaging changes nothing.** M is symmetric, so in the double sum the terms (j, k) and (k, j) are the same M, and they
add up to (w_jk + w_kj) M. Hence

    ½ Σ_j Σ_k w_jk M(x_j, x_k) = Σ over pairs of  ½ (w_jk + w_kj) M(x_j, x_k)

So storing one symmetric weight ω_jk = ½(w_jk + w_kj) per pair is the same penalty. `tests/test_priors.py` checks this
numerically. The derivative of this penalty with respect to x_l has both terms, the neighbors l picked and the voxels
that picked l (Schramm et al. 2018, eq. 13). It is called the **symmetric** Bowsher prior, and it is what we implement.

**The asymmetric variant.** A heuristic modification keeps only the first of those terms when updating x_l: the
neighbors l itself picked (Schramm et al. 2018, eq. 14). That is no longer the gradient of any known function, so there is no Φ to
climb. Schramm et al. report that it is stable in practice and performs slightly better than the symmetric prior. We
have not implemented it.

**Choices that differ between papers.** Schramm et al. use B = 4 of the 18 nearest neighbors. We follow the prototype's B
= 6 of 26 with distance weights, and sweep B. Ties (a perfectly flat MR image) go to the nearer neighbor, then at random
with a fixed seed.

**What it can't know.** The MR image says nothing about a PET-only lesion. There, the neighbors are picked by MR noise,
and the prior acts as an ordinary smoother on a thinner set of neighbors. Schramm et al. found little difference from
post-smoothed OSEM in a stand-alone lesion, and that at very high β all anatomical priors transfer non-shared gradients.

## De Pierro's update, for quadratic penalties

MLEM worked because its surrogate separates into one problem per voxel. The penalty couples voxels through (x_j − x_k)².
De Pierro (1995) separates that too.

**Step 1: split the difference.** With xⁿ the current image,

    x_j − x_k = ½ (2x_j − x_jⁿ − x_kⁿ) − ½ (2x_k − x_jⁿ − x_kⁿ)

**Step 2: convexity.** For any u and v, (½u − ½v)² ≤ ½u² + ½v². So

    (x_j − x_k)² ≤ ½ (2x_j − x_jⁿ − x_kⁿ)² + ½ (2x_k − x_jⁿ − x_kⁿ)²

Each term holds a single unknown, and at x = xⁿ both sides are equal.

**Step 3: the surrogate of Φ.** Take the MLEM surrogate and subtract this bound. For voxel j alone:

    Q_j(x_j) = c_j log x_j − s_j x_j − (β/4) Σ_k ω_jk (2x_j − x_jⁿ − x_kⁿ)²

Since we subtract an upper bound of R, ΣQ_j still lies below Φ and touches it at xⁿ, so Φ never decreases.

**Step 4: maximize.** Setting dQ_j/dx_j = 0 and multiplying by x_j gives a quadratic equation:

    a x_j² + b x_j − c_j = 0,    a = 2β Ω_j,    b = s_j − β S_j

with Ω_j = Σ_k ω_jk and S_j = Σ_k ω_jk (x_jⁿ + x_kⁿ). Its positive root is the update:

    x_jⁿ⁺¹ = 2 c_j / ( b + √(b² + 4 a c_j) )

At β = 0 it is c_j / s_j, the MLEM update. For b < 0 the code uses the equal form (√(b² + 4ac) − b) / (2a), which
avoids subtracting nearly equal numbers.

**Worked example.** Two voxels, each seen by its own bin (A = I, so s = (1, 1)), y = (1, 9), one pair with ω = 1, β = ¼.
Start from xⁿ = (1, 3).

- c = xⁿ · y / xⁿ = (1, 9).
- Ω = 1 and S = 1 + 3 = 4 for both voxels, so a = ½ and b = 1 − ¼ · 4 = 0.
- With b = 0 the root is √(c / a): x = (√2, √18) = (1.414, 4.243).

| Iteration | x₀ | x₁ | Φ |
| --- | --- | --- | --- |
| start | 1 | 3 | 5.388 |
| 1 | 1.414 | 4.243 | 6.696 |
| 2 | 1.888 | 4.677 | 6.982 |
| 3 | 2.194 | 4.932 | 7.084 |
| converged | 2.856 | 5.455 | 7.163 |

MLEM alone would go to y = (1, 9). The penalty pulls the two voxels toward each other.

## The update for RDP

RDP has no simple surrogate of this kind, so we climb Φ directly. The direction is the gradient, scaled as in EM:

    p = (x / s) ∇Φ(x) = ( c − s x − β x ∇R(x) ) / s

At β = 0, p = c/s − x, so a step of 1 is exactly the MLEM update. We then choose the step α ≥ 0 that maximizes Φ(x + αp)
while keeping x ≥ 0. L is concave and RDP is convex (Nuyts et al. 2002), so Φ is concave along the line, and bisection
on the sign of dΦ/dα finds its maximum. Since A(x + αp) = Ax + αAp, the whole search costs one extra forward projection.

## Choosing β

`reference_beta` sets a scale β₀ at which penalty and likelihood have about the same curvature at a typical voxel: the
likelihood curves like s/x, the quadratic penalty like Ω, and RDP like Ω/x. We then sweep a dimensionless β̃ = β/β₀. This
is a heuristic. **The same β̃ doesn't mean the same noise for different priors**, so methods are compared on
contrast-vs-noise curves, at equal noise, never at equal β̃.

## Results: the NEMA NU 4 phantom at 10 % dose

**Setup.** The full-dose MCGPU-PET run (2.25 × 10⁷ trues, 3.3 × 10⁶ scattered) is thinned to 10 %, five times with
different seeds, about 2.6 × 10⁶ counts each. Scatter enters as a known background (an oracle). MLEM runs 23 iterations,
and each MAP reconstruction runs 60 more from that image. The MR image is made from the phantom's own materials, with the
4 mm rod removed from it, so that rod is invisible in MR. So is the water insert, which looks like the water around it.
The air insert and the other rods are visible.

Rod values are the mean in the rod's core (radius d/2 − 0.5 mm, central 10 mm) over the true activity, 20 kBq/mL, so 1
is correct. (Dividing by the reconstructed uniform mean instead, as NEMA does, would favor any method whose uniform region
drifts up; see below.) Cold-insert values are NEMA spill-over ratios, over the uniform mean, so 0 is correct. Values are
mean ± standard deviation over the five realizations.

**At about 5 % noise**

| Method | %STD | Uniform / true | 3 mm rod (in MR) | 4 mm rod (not in MR) | 5 mm rod (in MR) | Water insert (not in MR) | Air insert (in MR) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLEM + 2 mm Gaussian | 5.5 | 1.001 | 0.669 ± 0.012 | 0.815 ± 0.013 | 0.829 ± 0.010 | 0.173 ± 0.003 | 0.177 ± 0.008 |
| Quadratic, β̃ = 0.3 | 4.4 | 1.016 | 0.845 ± 0.017 | 0.930 ± 0.015 | 0.932 ± 0.010 | 0.069 ± 0.004 | 0.074 ± 0.010 |
| RDP, β̃ = 0.3 | 5.1 | 1.010 | 0.965 ± 0.029 | 0.993 ± 0.024 | 0.982 ± 0.014 | 0.118 ± 0.003 | 0.117 ± 0.009 |
| Bowsher (B = 6), β̃ = 0.3 | 6.2 | 1.001 | 0.990 ± 0.019 | 0.964 ± 0.016 | 0.989 ± 0.016 | 0.065 ± 0.004 | 0.066 ± 0.010 |

**At about 3 % noise**

| Method | %STD | Uniform / true | 3 mm rod (in MR) | 4 mm rod (not in MR) | 5 mm rod (in MR) | Water insert (not in MR) | Air insert (in MR) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLEM + 3 mm Gaussian | 3.2 | 0.998 | 0.439 ± 0.005 | 0.626 ± 0.007 | 0.682 ± 0.007 | 0.214 ± 0.003 | 0.215 ± 0.007 |
| Quadratic, β̃ = 1 | 2.9 | 1.031 | 0.636 ± 0.007 | 0.765 ± 0.008 | 0.800 ± 0.007 | 0.194 ± 0.005 | 0.185 ± 0.012 |
| RDP, β̃ = 1 | 2.8 | 1.023 | 0.797 ± 0.016 | 0.890 ± 0.014 | 0.909 ± 0.010 | 0.250 ± 0.003 | 0.240 ± 0.008 |
| Bowsher (B = 6), β̃ = 1 | 2.9 | 1.002 | 0.993 ± 0.012 | 0.826 ± 0.010 | 0.993 ± 0.013 | 0.143 ± 0.005 | 0.077 ± 0.009 |

**What this shows.**

- **Bowsher keeps what the MR shows.** At about 3 % noise the MR-visible rods stay at 0.99, against 0.64–0.91 for the
  uniform priors.
- **It helps less where the MR is blind.** The MR-invisible 4 mm rod falls to 0.826. That is better than quadratic
  (0.765) but below RDP (0.890). Spill-over in the invisible water insert is 0.143, nearly twice that of the visible air
  insert (0.077).
- **So the prior's benefit follows the MR**, as its construction predicts. It didn't erase the MR-invisible rod here.
- **The uniform-region mean stays within 0.2 % of the truth with Bowsher at every β̃ tested.** At β̃ = 1 it rises by 3.1 %
  with quadratic and 2.3 % with RDP: edge ringing of the penalized estimate, explained below. Rods measured against that drifting mean would look
  2–3 points worse for the uniform priors, which is why the rod columns use the true activity. That change doesn't
  alter any conclusion above.

**Limits of this comparison.**

- The MR image comes from the phantom: perfect alignment, same voxels, same edges. Real PET-MR is harder.
- The five realizations are thinned from one full-dose run, so they share its noise. For a bin with N ~ Poisson(λ),
  two realizations thinned with keep probability p each have variance pλ but covariance p²λ: they correlate with
  coefficient p. Their spread therefore estimates pλ(1 − p), and the SDs above are low by √(1 − p) ≈ 0.95 at p = 0.1.
  This is exact for the counts and an approximation for the image metrics, which depend on the counts nonlinearly.
- B = 6 and the other settings are not tuned. A sweep of B = 3, 6, 12 was run on one realization only.
- This is one phantom. It says nothing about clinical images.

## Results: the warm-spheres phantom at 10 % dose

**Setup.** The same thinning, oracle scatter and five seeds as for NU 4, on the warm-spheres phantom
(`docs/image-quality.md`):
- **Data:** the full-dose run of 2026-11-24, at a_B = 7 kBq/mL, with 2.22 × 10⁷ trues and 3.89 × 10⁶ scattered
  coincidences. Each realization holds about 2.6 × 10⁶ counts.
- **MAP:** 300 iterations from the MLEM image at 23 iterations.
- **MLEM + Gaussian:** 23, 50 and 100 iterations, each with FWHM 0–6 mm.
- **MR:** `mr_surrogate`, σ = 0.5 mm, SNR 30.
- **Scripts:** `scripts/simulate_warm_spheres.py`, `reconstruct_warm_spheres.py`, `summarize_warm_spheres.py`.

**Why 300 iterations.** On realization 0, quadratic and RDP change CRC by 0.01 at most between 60 and 300 MAP
iterations. Bowsher's MR-visible 3 mm sphere does not settle: it goes from 0.82 to 1.06 at β̃ = 0.3. Rerun on the NU 4
data above, 300 iterations change no rod by more than 0.003, so the NU 4 results stand. Even at 300 iterations,
Bowsher's 3 mm sphere still rises by about 0.01 every 40 iterations.

**At equal noise.** The noise is measured across realizations, not as %STD (`docs/image-quality.md`). Each method's
curve is read at 8 % noise.

CRC, mean ± SD over five realizations, **MR-visible layer**:

| Method | 2 mm | 3 mm | 4 mm | 5 mm | 6 mm |
| --- | --- | --- | --- | --- | --- |
| MLEM 23 + Gaussian | 0.18 ± 0.04 | 0.24 ± 0.03 | 0.40 ± 0.04 | 0.54 ± 0.02 | 0.65 ± 0.02 |
| Quadratic | 0.16 ± 0.03 | 0.17 ± 0.02 | 0.29 ± 0.02 | 0.39 ± 0.02 | 0.50 ± 0.02 |
| RDP | 0.17 ± 0.04 | 0.24 ± 0.03 | 0.42 ± 0.04 | 0.58 ± 0.02 | 0.68 ± 0.02 |
| Bowsher (B = 6) | 0.94 ± 0.31 | 1.04 ± 0.12 | 0.98 ± 0.08 | 1.05 ± 0.04 | 1.04 ± 0.03 |

**MR-hidden layer** (the same spheres, absent from the MR):

| Method | 2 mm | 3 mm | 4 mm | 5 mm | 6 mm |
| --- | --- | --- | --- | --- | --- |
| MLEM 23 + Gaussian | 0.13 ± 0.02 | 0.26 ± 0.04 | 0.41 ± 0.04 | 0.55 ± 0.03 | 0.65 ± 0.04 |
| Quadratic | 0.12 ± 0.02 | 0.19 ± 0.02 | 0.29 ± 0.02 | 0.39 ± 0.01 | 0.50 ± 0.02 |
| RDP | 0.12 ± 0.02 | 0.27 ± 0.05 | 0.43 ± 0.04 | 0.58 ± 0.03 | 0.68 ± 0.04 |
| Bowsher (B = 6) | 0.12 ± 0.02 | 0.16 ± 0.02 | 0.25 ± 0.02 | 0.35 ± 0.01 | 0.45 ± 0.02 |

**What this shows.**

- **Bowsher recovers the MR-visible spheres fully:** CRC 0.94–1.05 at every size. The best method without the MR
  (RDP) reaches 0.68, on the 6 mm sphere.
- **Where the MR is blind, Bowsher gains nothing, and falls slightly below quadratic:** 0.16 against 0.19 on the
  3 mm sphere, 0.45 against 0.50 on the 6 mm sphere. RDP reaches 0.27 and 0.68. Why Bowsher falls below quadratic
  here is not explained yet.
- **Without the MR, RDP and MLEM + Gaussian are about level, and both beat quadratic.**
- **More MLEM iterations don't help at this noise.** In the visible layer, the 3 mm sphere reaches 0.24 at 23
  iterations, 0.22 at 50 and 0.20 at 100: the heavier filter the extra iterations need costs more than they gain.
- **The methods that don't use the MR agree between the layers within the SD,** as the mirror-symmetric phantom
  requires. They reconstruct the same data, so a tilt they share counts as one fluctuation, not four.
- **The MR-only disk** reads 1.012–1.016 for every method; Bowsher's is 1.016 ± 0.015. So Bowsher invents no edge,
  at this precision. The excess over 1 appears in methods that never see the MR, so MR guidance doesn't cause it.

**Limits of this comparison.**

- **The 2 mm sphere is noisy.** Its VOI is 8 voxels, and the true contrast over it is only 2.6 : 1 rather than
  4 : 1, because the sphere's surface cuts those voxels. CRC divides by that smaller contrast, so its noise grows
  (Bowsher: ± 0.31).
- **Interpolation.** CRC is read off linearly between settings. The nearest computed setting lies within 1.2 % noise
  of 8 % for MLEM, quadratic and RDP, and within 2.6–3.1 % for Bowsher.
- **The SDs are the spread of the five realizations,** low by about 5 % (√(1 − p), above). The means also carry the
  full-dose run's own noise, which all five realizations share.
- **The NU 4 limits above apply here too:** the MR comes from the phantom itself, scatter is an oracle, B = 6 is
  not tuned, and this is one phantom.

## Why the uniform mean rises with the uniform priors

At β̃ = 1 the uniform-region mean rises by 3.1 % with the quadratic penalty and 2.3 % with RDP, and by less than 0.2 %
with Bowsher. It is **edge ringing of the penalized estimate**: the image overshoots just inside the phantom's edge, and
the NEMA ROI includes that ring.

**The total doesn't rise.** At a MAP solution, every voxel with x_j > 0 satisfies
s_j x_j = x_j [Aᵀ(y/ȳ)]_j − β x_j ∂R/∂x_j. Summed over voxels:

    Σ_j s_j x_j = Σ_i y_i (Ax)_i / ȳ_i − β Σ_j x_j ∂R/∂x_j

The quadratic penalty is homogeneous of degree 2 and RDP of degree 1, so by Euler's theorem the last sum is 2R or R:
never negative. A penalty can only lower the sensitivity-weighted total, so a rise in one region is activity moved
from another. Our converged reconstructions satisfy this identity to 10⁻⁵.

**Where it goes.** Realization 0 and noise-free data y = Ax_true + b, β̃ = 1, 300 iterations from the MLEM start
(the diagnostic run for issue #25, 2026-11-20). Mean over the central 10 mm of the uniform region, by radius, over the true
activity:

| Radius (mm) | 0–1 | 4–5 | 7–8 | 10–11 | 12–13 | 13–14 | 14–15 | 15–16 (outside) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Quadratic | 1.010 | 1.016 | 1.031 | 1.047 | 1.002 | 0.896 | 0.657 | 0.233 |
| RDP | 1.008 | 1.012 | 1.022 | 1.038 | 1.017 | 0.947 | 0.741 | 0.151 |
| Bowsher (B = 6) | 1.000 | 1.001 | 1.001 | 1.001 | 1.001 | 1.001 | 1.000 | 0.001 |
| MLEM, 23 iterations | 1.000 | 1.002 | 1.004 | 1.001 | 1.004 | 1.047 | 0.874 | 0.091 |

(noise-free data). The uniform priors spread activity across the phantom's edge (radius 15 mm) and raise a ring 3–6 mm
inside it. The NEMA ROI (radius 11.25 mm) holds most of that ring, and its outer radii weigh most by area. The ROI
mean is +3.1 % (quadratic), +2.3 % (RDP) and +0.05 % (Bowsher) on noise-free data, and +2.8 %, +2.1 % and −0.2 % on
realization 0. It is not noise, and nothing changes between 60 and 300 iterations, so it is not convergence either.

**Why a ring.** Near any point, a quadratically penalized estimate acts like a linear filter, its local impulse
response (Fessler & Rogers 1996; Qi & Leahy 2000 for fully 3D PET): in frequency, about F(ω) / (F(ω) + β P(ω)), with
F the Fisher information of the data and P the penalty. *Approximation:* for an idealized space-invariant 3D scanner,
F ∝ 1/|ω| and a quadratic penalty gives P ∝ |ω|², so the filter is about 1 / (1 + cβ|ω|³). A filter 1 / (1 + |ω|^p)
has a non-negative kernel only for p ≤ 2; at p = 3 its kernel has negative side lobes, so an edge overshoots on its
inside. A 1D check: a unit step through 1 / (1 + |ω|²) rises to 1.000 without overshoot; through 1 / (1 + |ω|³), its
kernel dips to −1.5 % of its peak and the step overshoots to 1.016, about four kernel widths inside the edge.
A Gaussian post-filter has a positive kernel, so MLEM + Gaussian doesn't ring. RDP costs less across large jumps, so
it rings less. Bowsher's weights drop the pairs across the edge, so nothing is smoothed there and nothing rings.

**What follows.**

- Recovery coefficients over the NEMA uniform mean are biased low by this ring for the uniform priors, which is why
  our rod values use the true activity.
- On real data, where the true activity is unknown, a central ROI is less affected: within 5 mm of the axis the
  noise-free quadratic image is 1.010–1.016.
- The size depends on β and on the phantom's edges; these numbers hold for this phantom at β̃ = 1.

## Approximations and limits

- **Iterations.** MAP runs a finite number of iterations from an MLEM start, so it is close to converged, not exactly.
- **Support.** Pairs with a voxel outside the reconstruction support are dropped, so the voxels held at zero don't pull
  on their neighbors.
- **The MR image in our simulations** comes from the phantom itself: perfectly aligned, same edges, same voxels. Real
  PET-MR is less kind.

## References

- Shepp & Vardi, IEEE Trans Med Imaging 1(2):113–122, 1982.
- De Pierro, IEEE Trans Med Imaging 14(1):132–137, 1995.
- Nuyts, Bequé, Dupont & Mortelmans, IEEE Trans Nucl Sci 49(1):56–60, 2002.
- Bowsher et al., IEEE Nucl Sci Symp Conf Rec 4:2488–2492, 2004.
- Vunckx et al., IEEE Trans Med Imaging 31(3):599–612, 2012.
- Schramm et al., IEEE Trans Med Imaging 37(2):590–603, 2018.
- Fessler & Rogers, IEEE Trans Image Process 5(9):1346–1358, 1996.
- Qi & Leahy, IEEE Trans Med Imaging 19(5):493–506, 2000.