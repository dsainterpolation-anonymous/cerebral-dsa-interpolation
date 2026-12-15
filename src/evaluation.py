"""Evaluation labels and held-out scores: the scoring domain, each sequence's labels from all its
frames, the held-out frames' tags, and PSNR, SSIM, artery PSNR and tree fill counts; and the
summary and per-interval tables over every run of a dataset (python -m src.evaluation)."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion

from .data import fov_mask, resize_stack
from .phases import noise_sigma

NOISE_K = 5.0          # a point or pixel counts only if its peak is at least this many noise sigmas
SSIM_WIN = 11          # px: the SSIM window
HALF = SSIM_WIN // 2


# ---------------------------------- JSON ----------------------------------


# `x` as plain Python for JSON: numpy values converted, NaN and infinite floats as None (null).
def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# Write `data` as JSON.
def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(data), indent=1, sort_keys=True, allow_nan=False))
    return path


# ------------------------------- scoring domain -------------------------------


# Grey values resized to the grid (float64).
def grey_grid(raw, size):
    x = np.asarray(raw, np.float64)
    return resize_stack(x, tuple(size)) if size else x


# The most common grey level over `region` in every frame, and its share.
def subtracted_reference(grey_frames, region):
    vals = np.rint(grey_frames[region]).astype(np.int64).ravel()
    vals = vals[vals >= 0]
    if not vals.size:
        raise ValueError("no pixels to take the no-contrast grey level from")
    counts = np.bincount(vals)
    level = int(np.argmax(counts))
    return float(level), float(counts[level] / vals.size)


# The ground truth in the scoring domain: c = R - grey, R the background's most common level.
def truth(raw, size, region):
    g = grey_grid(raw, size)
    r, share = subtracted_reference(g, region)
    c = r - g
    ref = {"kind": "subtracted", "rule": "mode_non_artery_fov", "R": r, "R_share": share}
    return np.ascontiguousarray(np.moveaxis(c, -1, 0), np.float32), ref


# Frames on the model's scale (K, H, W) into the scoring domain.
def to_domain(x, params, r):
    x = np.asarray(x, np.float64)
    sub = x * params["top"] * (params["hi"] - params["lo"]) + params["lo"]
    return (r - params["level"] + sub).astype(np.float32)


# ---------------------------------- labels ----------------------------------


# Pixel indices sorted by tree point, and where each point's pixels start.
def point_groups(nearest, pixels):
    flat = np.flatnonzero(pixels.ravel())
    node = nearest.ravel()[flat]
    order = np.argsort(node, kind="stable")
    flat, node = flat[order], node[order]
    starts = np.flatnonzero(np.r_[True, node[1:] != node[:-1]])
    return flat, starts


# Each tree point's median over its pixels, per frame (K, P).
def point_values(frames, flat, starts):
    v = np.asarray(frames, np.float64).reshape(len(frames), -1)[:, flat]
    if not v.shape[1]:
        return np.zeros((len(frames), 0))
    return np.stack([np.median(g, axis=1) for g in np.split(v, starts[1:], axis=1)], axis=1)


# Phase of each frame: before_arrival, arterial, or later (from the blush frame on).
def phases(n, arrival, blush_frame):
    return ["before_arrival" if t < arrival else
            "later" if blush_frame is not None and t >= blush_frame else "arterial" for t in range(n)]


# A sequence's labels (arrays, info) from all its native frames and its all-frame tree file.
def build_labels(raw, size, maps, clock, text=None, zero_pixels=None, fill_share=0.5, fov_erosion=2,
                 psnr_percentiles=(0.01, 99.99)):
    n = raw.shape[-1]
    fov = fov_mask(raw, size, None, zero_pixels)
    if text is not None:
        fov = fov & ~np.asarray(text, bool)
    if fov_erosion:
        fov = binary_erosion(fov, iterations=fov_erosion, border_value=0)
    static = np.asarray(maps["static"], bool)
    if static.shape != fov.shape:
        raise ValueError(f"the tree file is on a {static.shape} grid, the labels on {fov.shape}")
    artery = np.asarray(maps["m_raw"], bool) & ~static & fov
    background = fov & ~artery
    arrival = int(maps["arrival"])
    blush = int(maps["blush_frame"])
    blush = blush if blush >= 0 else None
    arterial = np.asarray(maps["arterial_frames"], int)
    c, ref = truth(raw, size, background)
    sigma = noise_sigma(c, fov)
    inside = c[:, fov]
    lo, hi = (float(v) for v in np.percentile(inside, psnr_percentiles))

    # tree points, filled in the arterial frames
    tree = {"flat": np.zeros(0, int), "starts": np.zeros(0, int), "fill": np.zeros(0, int),
            "threshold": np.zeros(0)}
    nearest = maps.get("tree_pix_node_nearest")
    if nearest is not None and len(arterial):
        tf, ts = point_groups(np.asarray(nearest), (np.asarray(nearest) >= 0) & artery)
        if len(tf):
            pc = point_values(c, tf, ts)                     # (T, P)
            peak = pc[arterial].max(0)
            thr = fill_share * peak
            reached = pc[arterial] >= thr[None]
            ok = (peak >= NOISE_K * sigma) & reached.any(0)
            fill = arterial[np.argmax(reached, axis=0)]
            sizes = np.diff(np.r_[ts, len(tf)])
            own = np.repeat(ok, sizes)
            tree = {"flat": tf[own], "starts": np.r_[0, np.cumsum(sizes[ok])[:-1]].astype(int),
                    "fill": fill[ok], "threshold": thr[ok]}
    phase = phases(n, arrival, blush)
    arrays = {"fov": fov, "artery": artery, "truth": c,
              "tree_flat": tree["flat"], "tree_starts": tree["starts"], "tree_fill": tree["fill"],
              "tree_threshold": tree["threshold"].astype(np.float32)}
    info = {"times_s": [float(t) for t in clock], "grid": list(fov.shape),
            "arrival": arrival, "arterial_frames": arterial.tolist(),
            "phase": phase, "sigma": float(sigma),
            "psnr_lo": lo, "psnr_hi": hi, "reference": ref}
    return arrays, info


# ------------------------------ held-out frames ------------------------------


# Tags of each held-out frame (its window between input frames lo and hi, its phase) for one offset.
def held_out_tags(info, gaps):
    return [{"frame": h, "lo": lo, "hi": hi, "phase": info["phase"][h]}
            for lo, hi in gaps for h in range(lo + 1, hi)]


# ---------------------------------- scores ----------------------------------


# PSNR of the errors `err` against the sequence's range `span`.
def psnr(err, span):
    if not err.size:
        return float("nan")
    mse = float(np.mean(err ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(span ** 2 / mse)


# c mapped to [0, 1] through [lo, hi], clipped.
def map01(c, lo, hi):
    x = (np.asarray(c, np.float64) - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0).astype(np.float32)


# SSIM map of two (H, W) frames, one value per window wholly inside the image.
def ssim_map(a, b, data_range=1.0, sigma=1.5, k=(0.01, 0.03)):
    x = torch.arange(SSIM_WIN, dtype=torch.float32) - SSIM_WIN // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(a.device)

    # Separable Gaussian blur.
    def blur(img):
        img = F.conv2d(img, g.view(1, 1, 1, -1))
        return F.conv2d(img, g.view(1, 1, -1, 1))

    a, b = a[None, None].float(), b[None, None].float()
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1 = (k[0] * data_range) ** 2
    c2 = (k[1] * data_range) ** 2
    out = ((2 * mu_a * mu_b + c1) / (mu_a ** 2 + mu_b ** 2 + c1)
           * (2 * cov + c2) / (var_a + var_b + c2))
    return out[0, 0]


# SSIM averaged over the field-of-view pixels the windows centre on.
def ssim_fov(a, b, fov, device):
    m = ssim_map(torch.as_tensor(a, device=device), torch.as_tensor(b, device=device)).cpu().numpy()
    inside = fov[HALF:-HALF, HALF:-HALF]
    return float(m[inside].mean()) if inside.any() else float("nan")


# Tree points filling inside the window: true/false positives and negatives at frame h.
def fill_counts(pred, h, lo, hi, lab):
    if not len(lab["tree_fill"]):
        return {}
    sel = (lab["tree_fill"] > lo) & (lab["tree_fill"] <= hi)
    v = point_values(np.stack([lab["truth"][h], pred]), lab["tree_flat"], lab["tree_starts"])
    thr = lab["tree_threshold"]
    truly, said = v[0, sel] >= thr[sel], v[1, sel] >= thr[sel]
    return {"fill_n": int(truly.size), "fill_tp": int((truly & said).sum()),
            "fill_fp": int((~truly & said).sum()), "fill_fn": int((truly & ~said).sum())}


# One row per held-out frame: PSNR, SSIM, artery PSNR and tree fill counts (frames in the scoring domain).
def score_held_out(pred, tags, lab, info, device=None):
    lo, hi = info["psnr_lo"], info["psnr_hi"]
    span = hi - lo
    fov, art = lab["fov"], lab["artery"]
    rows = []
    for p, tag in zip(pred, tags):
        h = tag["frame"]
        true = lab["truth"][h]
        d = p - true
        row = dict(tag)
        row.update({"psnr": psnr(d[fov], span),
                    "ssim": ssim_fov(map01(p, lo, hi), map01(true, lo, hi), fov, device),
                    "artery_psnr": psnr(d[art], span)})
        row.update(fill_counts(p, h, tag["lo"], tag["hi"], lab))
        rows.append(row)
    return rows


# ---------------------------------- tables ----------------------------------


# Pooled fill F1 of held-out frame rows; NaN when no point truly fills.
def pooled_f1(g):
    tp, fp, fn = g["fill_tp"].sum(), g["fill_fp"].sum(), g["fill_fn"].sum()
    return 2 * tp / (2 * tp + fp + fn) if tp + fn > 0 else np.nan


# One row of metrics.json with null read back as NaN.
def nan_row(r):
    return {k: np.nan if v is None else v for k, v in r.items()}


# (runs, intervals, held-out frames) tables from every metrics.json under `base`.
def collect(base):
    import pandas as pd
    runs, intervals, frames = [], [], []
    for path in sorted(base.glob("*/*/o*/metrics.json")) + sorted(base.glob("*/*/metrics.json")):
        d = path.parent
        offset = int(d.name[1:]) if d.name[0] == "o" and d.name[1:].isdigit() else 0
        run = d.parent if d.name[0] == "o" and d.name[1:].isdigit() else d
        key = {"method": run.parent.name, "sequence": run.name, "offset": offset}
        m = json.loads(path.read_text())
        runs.append({**key, **nan_row(m["summary"])})
        intervals += [{**key, **nan_row(r)} for r in m["intervals"]]
        frames += [{**key, **nan_row(r)} for r in m["held_out_frames"]]
    return pd.DataFrame(runs), pd.DataFrame(intervals), pd.DataFrame(frames)


# Interval index of each scored interval: 0 the arrival interval, 1 the next, ...
def with_interval(g):
    g = g.sort_values(["sequence", "offset", "method", "lo"]).copy()
    run = g.groupby(["sequence", "offset", "method"])
    g["interval"] = run.cumcount() + (run.phase.transform("first") != "arrival").astype(int)
    return g


# Per sequence, method and interval: front index and arrival order pooled over the offsets by weight.
def per_sequence(g, weights=(("front_index", "front_index_weight"),
                             ("arrival_order", "arrival_order_weight"))):
    import pandas as pd
    rows = []
    for key, x in g.groupby(["sequence", "method", "interval"]):
        row = dict(zip(("sequence", "method", "interval"), key))
        for k, wk in weights:
            v, w = x[k].astype(float), x[wk].astype(float)
            ok = np.isfinite(v) & (w > 0)
            row[k] = float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# The summary and the per-interval front index and arrival order of one dataset and protocol.
def tables(base):
    import pandas as pd
    runs, intervals, held = collect(base)
    summary = {}
    for m, g in runs.groupby("method"):
        per_seq = g.groupby("sequence")[["front_index", "arrival_order"]].mean()
        summary[m] = {"method": m, "sequences": len(per_seq),
                      "front_index": per_seq.front_index.mean(),
                      "arrival_order": per_seq.arrival_order.mean()}
    after = held[held.phase != "before_arrival"] if len(held) else held
    for m, g in (after.groupby("method") if len(after) else []):
        summary[m].update({"psnr": g.psnr.mean(), "ssim": g.ssim.mean(),
                           "artery_psnr": g.artery_psnr.mean(), "fill_f1": pooled_f1(g),
                           "held_out_frames": len(g)})
    by_interval = []
    if len(intervals):
        for (m, i), x in per_sequence(with_interval(intervals)).groupby(["method", "interval"]):
            by_interval.append({"method": m, "interval": int(i), "sequences": len(x),
                                "front_index": x.front_index.mean(),
                                "arrival_order": x.arrival_order.mean()})
    return pd.DataFrame(list(summary.values())), pd.DataFrame(by_interval)


# Write a dataset's tables: python -m src.evaluation --out output --dataset isles [--protocol dense].
def main():
    import argparse
    import pandas as pd
    ap = argparse.ArgumentParser(description="Summary and per-interval tables over every run of a dataset.")
    ap.add_argument("--out", required=True, help="the runs' output folder (train.out)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--protocol", default="heldout", choices=["heldout", "dense"])
    args = ap.parse_args()
    summary, by_interval = tables(Path(args.out) / args.dataset / args.protocol)
    folder = Path(args.out) / args.dataset / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / f"{args.protocol}_summary.csv", index=False)
    by_interval.to_csv(folder / f"{args.protocol}_by_interval.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))
    print(f"-> {folder}")


if __name__ == "__main__":
    main()
