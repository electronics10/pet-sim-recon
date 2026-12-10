"""Image-quality metrics (docs/image-quality.md). Images and masks are numpy arrays in (z, y, x)."""

import numpy as np

from pet_sim_recon.phantoms import NemaIqPhantom, WarmSpheresPhantom


def pct_std(image, voi) -> float:
    """Noise: 100 x SD / mean over the voxels of voi (SD over voxels, ddof = 0)."""
    values = image[voi]
    return 100 * float(values.std()) / float(values.mean())


def ensemble_noise_pct(images, voi, shared_fraction=0.0) -> float:
    """Noise across realizations: 100 x RMS over the VOI of each voxel's SD across images, over the VOI's mean.

    Fixed structure (spill-out, rings, non-uniformity) is the same in every realization, so it cancels: only noise is
    left. Realizations thinned from one run with keep probability p share a fraction p of their variance; pass p as
    shared_fraction to undo that (docs/map-em.md).
    """
    values = np.stack([np.asarray(image)[voi] for image in images])
    variance = values.var(axis=0, ddof=1).mean() / (1 - shared_fraction)
    return 100 * float(np.sqrt(variance)) / float(values.mean())


def rc_mean(image, core, true_activity) -> float:
    """Partial-volume recovery: mean in the core over the true activity."""
    return float(image[core].mean()) / true_activity


def rc_nema(image, roi_yx, slab, uniform_mean) -> float:
    """NEMA NU 4: the largest pixel of the slab-averaged image inside the (y, x) ROI, over the uniform mean."""
    averaged = image[slab].mean(axis=0)
    return float(averaged[roi_yx].max()) / uniform_mean


def sor(image, insert_voi, uniform_mean) -> float:
    """Spill-over ratio: mean in a cold insert over the uniform mean."""
    return float(image[insert_voi].mean()) / uniform_mean


def crc(image, hot_voi, background_voi, true_hot, true_background) -> float:
    """Contrast recovery, NEMA NU 2 form: (C_H / C_B - 1) / (a_H / a_B - 1)."""
    measured_ratio = float(image[hot_voi].mean()) / float(image[background_voi].mean())
    return (measured_ratio - 1) / (true_hot / true_background - 1)


def value_at_noise(noise_pct, values, target_noise_pct) -> float:
    """A metric read off one method's curve at target_noise_pct, by linear interpolation between neighboring settings.

    noise_pct and values are in setting order (e.g. increasing smoothing). The curve must reach the target exactly once;
    otherwise the comparison at that noise is undefined.
    """
    exact = [k for k, noise in enumerate(noise_pct) if noise == target_noise_pct]
    crossings = [k for k in range(len(noise_pct) - 1)
                 if min(noise_pct[k], noise_pct[k + 1]) < target_noise_pct < max(noise_pct[k], noise_pct[k + 1])]
    if len(exact) + len(crossings) != 1:
        raise ValueError(f"the curve reaches {target_noise_pct} % noise {len(exact) + len(crossings)} times, not once")
    if exact:
        return float(values[exact[0]])
    k = crossings[0]
    weight = (target_noise_pct - noise_pct[k]) / (noise_pct[k + 1] - noise_pct[k])
    return float(values[k] + weight * (values[k + 1] - values[k]))


def nema_iq_metrics(image, phantom: NemaIqPhantom, true_activity) -> dict:
    """The NEMA NU 4 set: noise, uniform mean, rc_mean (rods >= 2 mm), rc_nema (all rods), both spill-over ratios."""
    image = np.asarray(image)
    uniform = phantom.uniform_voi()
    uniform_mean = float(image[uniform].mean())
    result = {"pct_std": pct_std(image, uniform), "uniform_over_true": uniform_mean / true_activity}
    slab = phantom.rods_slab()
    for diameter_mm in phantom.geometry.rod_diameters_mm:
        result[f"rc_nema_{diameter_mm:g}mm"] = rc_nema(image, phantom.rod_roi_yx(diameter_mm), slab, uniform_mean)
        if diameter_mm >= 2:
            result[f"rc_mean_{diameter_mm:g}mm"] = rc_mean(image, phantom.rod_core(diameter_mm), true_activity)
    for name in ("water", "air"):
        result[f"sor_{name}"] = sor(image, phantom.insert_voi(name), uniform_mean)
    return result


def warm_spheres_metrics(image, phantom: WarmSpheresPhantom) -> dict:
    """Per layer ("visible", "hidden"): noise and mean of the background, CRC and rc_mean of every sphere.

    The true values in CRC and rc_mean are the true image's means over the same VOIs, so the true image scores
    exactly 1 and the voxels cut by a sphere's surface don't count against the method. mr_only_ratio is the PET mean
    in the MR-only disk over that of the ring around it: 1 means no invented edge.
    """
    image = np.asarray(image)
    truth = phantom.voxel_object.activity_Bq_per_mL
    result = {}
    for layer, _ in phantom.geometry.layer_z_mm:
        background = phantom.background_voi(layer)
        true_background = float(truth[background].mean())
        result[f"pct_std_{layer}"] = pct_std(image, background)
        result[f"background_over_true_{layer}"] = float(image[background].mean()) / true_background
        for diameter_mm in phantom.geometry.sphere_diameters_mm:
            sphere = phantom.sphere_voi(layer, diameter_mm)
            true_sphere = float(truth[sphere].mean())
            result[f"crc_{layer}_{diameter_mm:g}mm"] = crc(image, sphere, background, true_sphere, true_background)
            result[f"rc_mean_{layer}_{diameter_mm:g}mm"] = rc_mean(image, sphere, true_sphere)
    result["mr_only_ratio"] = float(image[phantom.mr_only_voi()].mean()) / float(image[phantom.mr_only_surround_voi()].mean())
    return result


def ensemble_summary(records: list[dict]) -> dict:
    """Mean and SD (ddof = 1) of every key over noise realizations: {key: {"mean": ..., "sd": ...}}."""
    return {key: {"mean": float(np.mean([r[key] for r in records])), "sd": float(np.std([r[key] for r in records], ddof=1))}
            for key in records[0]}
