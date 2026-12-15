"""A run's phases: the contrast arrival from its vessel masks, and the capillary blush (the end of the
arterial phase) and the no-contrast level from its frames.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import label


# First frame whose mask (text left out) holds a piece of at least min_share of the grid; None without.
def mask_arrival(masks, use=None, text=None, min_share=0.0015):
    frames = (np.arange(len(masks)) if use is None
              else np.asarray(use, int))
    grid = int(np.prod(masks.shape[1:]))
    keep = (np.ones(masks.shape[1:], bool) if text is None
            else ~np.asarray(text, bool))
    for t in frames:
        lab = label(np.asarray(masks[int(t)], bool) & keep, connectivity=2)
        if lab.max() and np.bincount(lab.ravel())[1:].max() >= (
                min_share * grid):
            return int(t)
    return None


# (arterial frames, frames from the blush on, blush frame), at least min_frames arterial.
def arterial_frames(phase, n_frames, arrival, use=None, min_frames=2):
    frames = np.arange(n_frames) if use is None else np.asarray(use, int)
    blush_frame = phase["blush_frame"]
    end = n_frames if blush_frame is None else blush_frame
    arterial = frames[(frames >= arrival) & (frames < end)]
    if len(arterial) < min_frames:
        arterial = frames[frames >= arrival][:min_frames]
        after = frames[frames > arterial[-1]] if len(arterial) else frames
        blush_frame = int(after[0]) if len(after) else None
        end = n_frames if blush_frame is None else blush_frame
    return arterial, frames[frames >= end], blush_frame


# Robust sigma: mean |deviation| from the median up to its 90th percentile, over that of a normal.
def robust_sigma(v, axis=None, trimmed_mad=0.6573):
    v = np.asarray(v, float)
    if axis is None:
        v, axis = v.ravel(), 0
    d = np.abs(v - np.median(v, axis=axis, keepdims=True))
    cut = np.quantile(d, 0.9, axis=axis, keepdims=True)
    keep = d <= cut
    mean = (np.where(keep, d, 0).sum(axis=axis)
            / np.maximum(keep.sum(axis=axis), 1))
    return mean / trimmed_mad


# The pixels of y (T, N) that change over the frames (all when none does).
def changing_pixels(y):
    m = y.max(0) > y.min(0)
    return m if m.any() else np.ones(y.shape[1], bool)


# Noise sigma from frame-to-frame differences on low-peak field-of-view pixels.
def noise_sigma(frames, fov):
    y = np.asarray(frames[:, fov], float)
    y = y[:, changing_pixels(y)]
    peak = y.max(0)
    d = np.diff(y[:, peak <= np.median(peak)], axis=0).ravel()
    if not len(d):
        return float("nan")
    return float(robust_sigma(d) / np.sqrt(2))


# Pixels whose range stays under k sigma (none: the `lowest` share of ranges).
def never_filling_pixels(y, sigma, keep=None, k=5.0, lowest=0.1):
    keep = np.ones(y.shape[1], bool) if keep is None else keep
    spread = y.max(0) - y.min(0)
    never = keep & (spread <= k * sigma)
    if not never.any():
        never = keep & (spread <= np.quantile(spread[keep], lowest))
    return never


# Per frame: level, spread and noise ratio over the pixels `never`.
def frame_stats(y, never):
    v = y[:, never]
    level = np.median(v, axis=1)
    spread = robust_sigma(v, 1)
    noise = robust_sigma(v - np.median(v, axis=0, keepdims=True), 1)
    typical = np.median(noise)
    ratio = noise / typical if typical > 0 else np.ones(len(y))
    return level, spread, ratio


# {level, sigma}: the no-contrast level of one view's frames (quiet frames: noise ratio up to `quiet`).
def no_contrast_level(frames, fov, quiet=1.5):
    y = np.asarray(frames[:, fov], float)
    sigma = noise_sigma(frames, fov)
    keep = changing_pixels(y)
    never = never_filling_pixels(y, sigma, keep)
    flevel, spread, ratio = frame_stats(y, never)
    typical = np.median(spread)
    flat = y - flevel[:, None]
    if typical > 0:
        flat = flat / np.where(spread > 0, spread / typical, 1.0)[:, None]
    calm = ratio <= quiet
    never = never_filling_pixels(
        flat[calm] if calm.sum() >= 2 else flat, sigma, keep)
    return {"level": float(np.median(y[:, never])), "sigma": sigma}


# Sharpness and diffuse-contrast curves from frame `start` on, and the no-contrast level.
def phase_curves(frames, fov, start, sigma=3.0, use=None):
    if use is not None:
        use = np.asarray(use, int)
        part = phase_curves(frames[use], fov,
                            int(np.flatnonzero(use == start)[0]), sigma)
        out = {"no_contrast": part["no_contrast"]}
        for name in ("sharpness", "diffuse"):
            out[name] = np.full(len(frames), np.nan)
            out[name][use] = part[name]
        return out
    e = np.clip(frames[:, fov], 0, None)
    total = e.sum(1)
    level = no_contrast_level(frames, fov)
    img = np.zeros((len(e),) + fov.shape)
    img[:, fov] = e
    weight = gaussian_filter(fov.astype(float), sigma)[fov]
    hp = e - gaussian_filter(img, (0, sigma, sigma))[:, fov] / weight
    sharp = np.full(len(e), np.nan)
    for t in range(start, len(e)):
        if total[t] > 0:
            sharp[t] = np.abs(hp[t]).sum() / total[t]
    diffuse = np.median(e, 1)
    diffuse[:start] = np.nan
    return {"sharpness": sharp, "diffuse": diffuse, "no_contrast": level}


# Both curves over their peaks before diffuse's peak, and that window's end.
def rule_curves(curves):
    diffuse = np.asarray(curves["diffuse"], float)
    if not np.isfinite(diffuse).any():
        return None
    end = int(np.nanargmax(diffuse)) + 1
    out = []
    for name in ("sharpness", "diffuse"):
        c = np.asarray(curves[name], float)
        peak = (np.nanmax(c[:end]) if np.isfinite(c[:end]).any()
                else np.nan)
        if not peak > 0:
            return None
        out.append(c / peak)
    return out[0], out[1], end


# Fractional frame where scaled diffuse first reaches scaled sharpness; nan without.
def crossing_frame(curves):
    scaled = rule_curves(curves)
    if scaled is None:
        return np.nan
    sharp, diffuse, end = scaled
    gap = sharp - diffuse
    idx = [t for t in range(end) if np.isfinite(gap[t])]
    for a, b in zip(idx, idx[1:]):
        if gap[a] >= 0 > gap[b]:
            return a + (b - a) * gap[a] / (gap[a] - gap[b])
    return np.nan


# {blush_frame, no_contrast} of one view: the first frame of the capillary blush, and the level.
def find_blush_frame(frames, fov, start, use=None, sigma=3.0, scale=1.0):
    curves = phase_curves(frames, fov, start, sigma * float(scale), use)
    cross = crossing_frame(curves)
    blush_frame = int(np.ceil(round(cross, 6))) if np.isfinite(cross) else None
    return {"blush_frame": blush_frame, "no_contrast": curves["no_contrast"]}
