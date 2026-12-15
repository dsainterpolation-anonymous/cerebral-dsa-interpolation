"""Loading a DSA sequence, its frame times and preprocessing, and splitting its frames.

Files: <root>/DSATr/<subject>_<view>_0000.nii.gz, (H, W, T) frames already subtracted (contrast dark).
Frame times: a CSV with one row per sequence (subject, view, n_frames, times_s; optional label, spacing_mm).
"""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import convex_hull_image
from skimage.transform import resize

TEXT_PAD = 2            # native px: burned-in text widened by this
ZERO_MEANINGS = ("contrast", "text")
HELD_OUT_STEP = 2       # every other frame held out


# What an exact 0 in the files is (data.zero_pixels): the densest contrast or burned-in text.
def zero_means(zero_pixels):
    if zero_pixels not in ZERO_MEANINGS:
        raise ValueError(f"data.zero_pixels must be one of {ZERO_MEANINGS}, got {zero_pixels!r}")
    return zero_pixels


# ------------------------------ frame times ------------------------------


# Rows of the frame-times CSV by (subject, view).
@lru_cache(maxsize=8)
def frame_rows(path):
    with open(path, newline="") as fh:
        return {(r["subject"], r["view"]): r for r in csv.DictReader(fh)}


# The frame-times row of one sequence; an error if it is missing.
def frame_row(path, subject, view):
    if not path or not Path(path).exists():
        raise ValueError(f"no frame-times file {path!r}: every sequence needs its frame times "
                         "(data.frame_times)")
    row = frame_rows(str(path)).get((subject, view))
    if row is None:
        raise ValueError(f"{subject} view {view} has no frame times in {path}")
    return row


# Frame times in seconds from frame 0.
def frame_clock(path, subject, view, n_frames):
    r = frame_row(path, subject, view)
    t = np.asarray([float(x) for x in r["times_s"].split()])
    if int(r["n_frames"]) != n_frames or len(t) != n_frames:
        raise ValueError(f"{subject} view {view}: {n_frames} frames, {len(t)} frame times in {path}")
    return t - t[0]


# (row, col) mm per native pixel, or None when the row has no spacing.
def native_spacing(path, subject, view):
    sp = (frame_row(path, subject, view).get("spacing_mm") or "").split()
    return (float(sp[0]), float(sp[1])) if len(sp) == 2 else None


# (row, col) mm per grid pixel; None without a spacing.
def grid_spacing(native, native_shape, size):
    if native is None:
        return None
    return tuple(float(m) * n / g for m, n, g in zip(native, native_shape, size))


# ----------------------------- preprocessing -----------------------------


# (H, W, T) float32 frames of a sequence as stored.
def load_raw(dcfg, subject, view):
    label = frame_row(dcfg["frame_times"], subject, view).get("label") or view   # the file's view letter
    p = Path(dcfg["root"]) / "DSATr" / f"{subject}_{label}_0000.nii.gz"
    return np.squeeze(np.asarray(nib.load(str(p)).dataobj, dtype=np.float32))


# Contrast made positive: the run's level (plus its noise lift) less the frame, 0 outside the field.
def subtract(seq, stats_from=None, zero_pixels=None):
    ref = seq if stats_from is None else seq[..., stats_from]
    valid = valid_region(seq, stats_from, zero_pixels)
    vals = ref[valid]                                   # (N, T)
    level, lift = 0.0, 0.0
    if vals.size:
        level = float(np.median(vals))
        lift = float(np.median(vals.max(-1) - np.median(vals, -1)))
    out = (level + lift) - seq
    return np.where(valid[..., None], out, 0.0).astype(np.float32)


# Pixels masked out by the dataset's preparation (negative in every frame).
def masked_overlay(seq, frames=None):
    ref = seq if frames is None else seq[..., frames]
    return (ref < 0).all(-1)


# Pixels 0 in every frame and joined to the image edge (outside the detector's field).
def outside_field(ref):
    pieces, _ = ndimage.label((ref == 0).all(-1))
    edge = np.unique(np.r_[pieces[0], pieces[-1], pieces[:, 0], pieces[:, -1]])
    return np.isin(pieces, edge[edge > 0])


# Pixels whose 0 is clipped image (0 in some frames only, away from the field's edge), not text.
def clipped_zeros(ref, margin=32):
    zero = ref == 0
    outside = outside_field(ref)
    pieces, n = ndimage.label(zero.any(-1) & ~outside, structure=np.ones((3, 3), bool))
    if not n:
        return pieces > 0
    text = np.zeros(n + 1, bool)
    text[np.unique(pieces[zero.all(-1)])] = True
    border = outside.copy()
    border[0] = border[-1] = border[:, 0] = border[:, -1] = True
    dist = ndimage.distance_transform_edt(~border)
    text[1:] |= ndimage.minimum(dist, pieces, np.arange(1, n + 1)) <= margin
    text[0] = True
    return ~text[pieces]


# Burned-in text: zeros not outside and not clipped, with the small holes they enclose, widened.
def burned_in_text(ref, pad=TEXT_PAD, text_hole_max=2000):
    zero = (ref == 0).any(-1)
    if not zero.any():
        return zero
    text = zero & ~outside_field(ref) & ~clipped_zeros(ref)
    holes, _ = ndimage.label(ndimage.binary_fill_holes(text) & ~text)
    small = np.bincount(holes.ravel()) <= text_hole_max
    small[0] = False
    text |= small[holes]
    return ndimage.binary_dilation(text, iterations=pad) if pad else text


# Pixels inside the detector's field of view, judged from `frames` (None: all).
def valid_region(seq, frames=None, zero_pixels=None):
    ref = seq if frames is None else seq[..., frames]
    masked = masked_overlay(ref)
    lit = (ref.sum(-1) != 0) & ~masked
    if zero_means(zero_pixels) == "text":
        return lit & ~burned_in_text(ref)
    if not lit.any():
        return lit
    hull = convex_hull_image(lit)
    pieces, _ = ndimage.label(~lit | ~hull, structure=np.ones((3, 3), bool))
    rim = np.isin(pieces, np.unique(pieces[~hull]))
    return hull & ~rim & ~masked


# (lo, hi) of the linear scale: 0 stays 0, the hi percentile goes to 1.
def scale_range(sub, valid=None, hi_pct=99.5, stats_from=None):
    ref = sub if stats_from is None else sub[..., stats_from]
    pool = ref[valid] if valid is not None else ref
    lo, hi = 0.0, np.percentile(pool, hi_pct)
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


# The run's maximum on the scaled frames, leaving out dark (text) and floor pixels; at least 1.
def run_top(raw, x, valid, stats_from=None, size=None, zero_pixels=None, top_pct=99.99,
            dark_share=0.05, floor_levels=3, dark_cover=1e-6):
    ref_raw = raw if stats_from is None else raw[..., stats_from]
    fov_raw = ref_raw[valid]
    levels = np.unique(fov_raw[fov_raw > 0])
    low = levels[:floor_levels].max() if len(levels) else 0.0
    darkest = ref_raw.min(-1)
    dark = valid & ((darkest <= dark_share * np.median(fov_raw)) | (darkest <= low))
    if zero_means(zero_pixels) == "contrast":
        dark = np.zeros_like(valid)
    clean = valid & ~dark
    if size is not None:
        # A mask resized onto the grid.
        def onto(m):
            return resize(m.astype(np.float32), size, order=1, preserve_range=True,
                          anti_aliasing=False)
        clean = (onto(valid) >= 0.5) & (onto(dark) <= dark_cover)
    ref = x if stats_from is None else x[..., stats_from]
    vals = ref[clean]
    return max(float(np.percentile(vals, top_pct)), 1.0) if vals.size else 1.0


# (H, W, T) -> (*size, T) bilinear, anti-aliased resize.
def resize_stack(x, size):
    return resize(x, (*size, x.shape[-1]), preserve_range=True, anti_aliasing=True, order=1)


# The subtraction's reference level (the run's level plus its noise lift).
def domain_reference(raw, valid, stats_from=None):
    ref = raw if stats_from is None else raw[..., stats_from]
    vals = ref[valid]
    level = float(np.median(vals)) if vals.size else 0.0
    lift = float(np.median(vals.max(-1) - np.median(vals, -1))) if vals.size else 0.0
    return {"level": level + lift}


# Frames (T, H, W) in [0, 1]: subtract, scale, resize, divide by the run's maximum; and the parameters used.
def preprocess(raw, size, stats_from, zero_pixels):
    valid = valid_region(raw, stats_from, zero_pixels)
    sub = subtract(raw, stats_from, zero_pixels)
    lo, hi = scale_range(sub, valid, stats_from=stats_from)
    x = (sub - lo) / (hi - lo)
    if size is not None:
        x = resize_stack(x, size)
    top = run_top(raw, x, valid, stats_from, size, zero_pixels)
    x = np.clip(x / top, 0.0, 1.0)
    frames = np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)
    params = {"lo": float(lo), "hi": float(hi), "top": float(top), "subtracted": True,
              **domain_reference(raw, valid, stats_from)}
    return frames, top, params


# Field of view on the model's grid (bilinear resize thresholded at 0.5).
def fov_mask(raw, size=None, frames=None, zero_pixels=None):
    valid = valid_region(raw, frames, zero_pixels)
    if size is None:
        return valid
    return resize(valid.astype(np.float32), size, order=1, preserve_range=True,
                  anti_aliasing=False) >= 0.5


# ------------------------------- the frames -------------------------------


# Kept frames, held-out frames and the windows between anchors, holding out every other frame.
def held_out_windows(n_frames, offset, step=HELD_OUT_STEP):
    anchors = np.arange(offset, n_frames, step)
    if len(anchors) < 2:
        return None
    gaps = [(int(a), int(b)) for a, b in zip(anchors[:-1], anchors[1:])]
    held = np.concatenate([np.arange(a + 1, b) for a, b in gaps])
    kept = np.setdiff1d(np.arange(n_frames), held)
    return kept, held, gaps


# Offsets of a sequence that hold out at least one frame.
def held_out_offsets(n_frames, step=HELD_OUT_STEP):
    return [r for r in range(step) if r + step <= n_frames - 1]


# A sequence's offset with no held-out window.
class NoWindow(ValueError):
    pass


# One sequence (one view): preprocessed frames, field of view, clock and frame split.
@dataclass
class Sequence:
    subject: str
    view: str
    frames: torch.Tensor        # (T, 1, H, W) float32 in [0, 1]
    fov: torch.Tensor           # (1, H, W) bool
    times: torch.Tensor         # (T,) model time in [0, 1]
    fit_idx: np.ndarray
    held_idx: np.ndarray
    protocol: str = "dense"     # "heldout" (every other frame held out) or "dense" (all fitted)
    offset: int = None          # the held-out offset (None: every frame fitted)
    gaps: list = None           # the held-out windows (lo, hi) between input frames
    raw: np.ndarray = None      # (H, W, T) native frames
    clock: np.ndarray = None    # seconds from frame 0
    top: float = None           # the frames' divisor
    params: dict = None         # preprocessing parameters (for the scoring domain)

    # Frames as the video draws them (times the divisor).
    def displayed(self, x):
        return x * float(self.top)

    # The run's duration in seconds (one unit of model time).
    @property
    def duration(self):
        return max(float(self.clock[-1] - self.clock[0]), 1e-6)

    # Number of frames.
    @property
    def n_frames(self):
        return self.frames.shape[0]

    # "o0" for a held-out split at offset 0, None when every frame is fitted.
    @property
    def split_tag(self):
        return f"o{self.offset}" if self.protocol == "heldout" else None


# Load one sequence (`raw`: its native frames if already read) and split it: "heldout" or "dense".
def load(dcfg, subject, view, protocol="dense", offset=0, raw=None):
    size = tuple(dcfg["size"])
    zero_pixels = dcfg["zero_pixels"]
    zero_means(zero_pixels)
    raw = load_raw(dcfg, subject, view) if raw is None else raw
    n = raw.shape[-1]
    clock = frame_clock(dcfg["frame_times"], subject, view, n)
    if protocol == "heldout":
        w = held_out_windows(n, offset)
        if w is None:
            raise NoWindow(f"{n} frames give no held-out window at offset {offset}")
        fit_idx, held_idx, gaps = w
    elif protocol == "dense":
        fit_idx, held_idx, offset, gaps = np.arange(n), np.arange(n)[n:], None, None
    else:
        raise ValueError(f"protocol must be heldout or dense, got {protocol!r}")
    frames, top, params = preprocess(raw, size, fit_idx, zero_pixels)
    fov = torch.from_numpy(fov_mask(raw, size, fit_idx, zero_pixels)[None])
    times = torch.tensor(clock / max(clock[-1], 1e-6), dtype=torch.float32)
    return Sequence(subject, view, torch.from_numpy(frames[:, None]), fov, times,
                    fit_idx, held_idx, protocol=protocol, offset=offset, gaps=gaps, raw=raw,
                    clock=clock, top=top, params=params)


# (times, at): a grid every `step` s with each frame time in place of its nearest grid point.
def video_clock(seq, step):
    c = np.asarray(seq.clock, float)
    grid = c[0] + step * np.arange(int(np.floor((c[-1] - c[0]) / step + 1e-9)) + 1)
    keep = np.ones(len(grid), bool)
    keep[np.clip(np.rint((c - c[0]) / step).astype(int), 0, len(grid) - 1)] = False
    times = np.sort(np.concatenate([grid[keep], c]))
    return times, np.searchsorted(times, c)


# Model times of `video_clock`, and each frame's index among them.
def video_times(seq, step):
    times, at = video_clock(seq, step)
    return torch.tensor(times / seq.duration, dtype=torch.float32), at
