"""Dense-sampling metrics of one sequence: a method sampled every STEP seconds, scored on how its
filling front moves along the artery tree inside each gap between fitted frames."""

import warnings
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

from . import evaluation
from .data import video_clock

STEP = 0.05                     # s between the dense samples
NOISE_K = evaluation.NOISE_K
MIN_POINTS = 10                 # in-gap tree points for a gap to count


# Dense sample times every `step` s, with each native frame's time in place of its nearest sample.
def grid(clock, step=STEP):
    c = np.asarray(clock, float)
    return video_clock(SimpleNamespace(clock=c), step)


# The reference on a coarser grid, and the indices of those samples in the reference grid.
def coarser(ref, step):
    own = float(ref.get("step_s", STEP))
    n = int(round(step / own))
    if n < 1 or abs(n * own - step) > 1e-9:
        raise ValueError(f"step {step} s: not a whole number of the "
                         f"reference's {own} s steps")
    times, at = grid(ref["clock"], step)
    fine = np.asarray(ref["times"], float)
    idx = np.clip(np.searchsorted(fine, times - 1e-9), 0, len(fine) - 1)
    if not np.allclose(fine[idx], times, rtol=0, atol=1e-6):
        raise ValueError(f"the {step} s grid is not among the reference grid's times")
    out = dict(ref)
    out.update(times=times, at=at, step_s=float(step))
    return out, idx


# The reference with its gaps between the given native frames instead of every frame.
def with_gap_ends(ref, ends):
    ends = np.unique(np.asarray(ends, int))
    if ends[0] != 0 or ends[-1] != len(ref["clock"]) - 1:
        raise ValueError(f"gap ends {ends.tolist()}: the first and last "
                         "native frames must be among them")
    return {**ref, "gap_ends": ends}


# The native frames the gaps run between.
def gap_ends(ref):
    ends = ref.get("gap_ends")
    if ends is None:
        return np.arange(len(ref["clock"]))
    return np.asarray(ends, int)


# The (lo, hi) gap ends holding each frame; -1 outside the ends.
def gap_of(frames, ends):
    f = np.asarray(frames, int)
    ends = np.asarray(ends, int)
    i = np.searchsorted(ends, f, side="left")
    ok = (i >= 1) & (i < len(ends))
    lo = np.where(ok, ends[np.clip(i - 1, 0, len(ends) - 1)], -1)
    hi = np.where(ok, ends[np.clip(i, 0, len(ends) - 1)], -1)
    return lo, hi


# First time each curve reaches half its own peak, linear between samples.
def half_peak_time(curves, times):
    curves = np.asarray(curves, np.float64)
    peak = curves.max(0)
    thr = 0.5 * peak
    above = curves >= thr[None]
    j = np.argmax(above, axis=0)
    out = np.full(curves.shape[1], np.nan)
    ok = peak > 0
    first = ok & (j == 0)
    out[first] = times[0]
    mid = ok & (j > 0)
    jj = j[mid]
    cols = np.flatnonzero(mid)
    y0, y1 = curves[jj - 1, cols], curves[jj, cols]
    w = np.where(y1 > y0, (thr[cols] - y0) / np.where(y1 > y0, y1 - y0, 1),
                 1.0)
    out[cols] = times[jj - 1] + w * (times[jj] - times[jj - 1])
    return out


TREE_KEYS = ("node_branch", "node_phi_mm", "parent")


# The labels' tree points with each point's tree node and distance from the root.
def tree_points(lab, nearest=None, node_phi=None):
    flat = np.asarray(lab.get("tree_flat", np.zeros(0, int)), int)
    starts = np.asarray(lab.get("tree_starts", np.zeros(0, int)), int)
    phi = np.full(len(starts), np.nan, np.float32)
    node = np.full(len(starts), -1, np.int64)
    if nearest is not None and len(starts):
        node = np.asarray(nearest).ravel()[flat[starts]].astype(np.int64)
        if node_phi is not None:
            phi = np.asarray(node_phi, np.float32)[node]
    return {"tree_flat": flat, "tree_starts": starts,
            "tree_fill": np.asarray(lab.get("tree_fill", np.zeros(0, int)),
                                    int),
            "tree_phi": phi, "tree_node": node}


# The dense reference of a sequence: its native artery curves, the tree and its points, and the timing.
def reference(lab, info, tree, nearest=None):
    node_phi = tree["node_phi_mm"]
    clock = np.asarray(info["times_s"], float)
    times, at = grid(clock)
    truth = np.asarray(lab["truth"], np.float32)
    artery = np.asarray(lab["artery"], bool)
    flat = np.flatnonzero(artery.ravel())
    curves = truth.reshape(len(truth), -1)[:, flat]
    arterial = np.asarray(info["arterial_frames"], int)
    arrays = dict(times=times, at=at, clock=clock, artery_flat=flat,
                  artery_native=curves.astype(np.float32),
                  **{f"tree_{k}": tree[k] for k in TREE_KEYS}, **tree_points(lab, nearest, node_phi))
    return {**{k: np.asarray(v) for k, v in arrays.items()},
            "step_s": STEP, "grid": info["grid"], "arrival": info["arrival"], "sigma": info["sigma"],
            "arterial_frames": [int(k) for k in arterial],
            "arterial_end_s": (float(clock[max(arterial)]) if len(arterial) else float(clock[-1]))}


# A method's dense frames reduced to its artery curves and tree arrivals.
def sample_products(dense, ref):
    n = len(ref["times"])
    if len(dense) != n:
        raise ValueError(f"{len(dense)} dense frames, the grid has {n}")
    flat = np.asarray(dense, np.float32).reshape(n, -1)
    curves = flat[:, ref["artery_flat"]]
    out = {"artery_curves": curves.astype(np.float32)}
    if len(ref.get("tree_starts", ())):
        from .evaluation import point_values
        g = flat[:, ref["tree_flat"]]            # the tree pixels alone
        pts = point_values(g, np.arange(g.shape[1]), ref["tree_starts"])
        # half the point's own peak over the arterial frames' span, as in the labels
        span = ref["times"] <= ref.get("arterial_end_s", ref["times"][-1]) \
            + 1e-9
        ta = half_peak_time(pts[span], ref["times"][span])
        out["tree_arrival"] = ta.astype(np.float32)
        out["tree_position"] = in_gap_position(
            ta, ref["tree_fill"], ref["clock"],
            gap_ends(ref)).astype(np.float32)
    return out


# Where each time falls in the gap holding its point's fill frame: 0 at its start, 1 at its end.
def in_gap_position(t, fill, clock, ends=None):
    c = np.asarray(clock, float)
    fill = np.asarray(fill, int)
    ends = np.arange(len(c)) if ends is None else ends
    lo, hi = gap_of(fill, ends)
    out = np.full(len(fill), np.nan)
    ok = (lo >= 0) & np.isfinite(t)
    out[ok] = ((np.asarray(t, float)[ok] - c[lo[ok]])
               / (c[hi[ok]] - c[lo[ok]]))
    return out


# Spearman rho of one piece's times against distance from the root; None when it has no order.
def order_rho(phi, t):
    if len(phi) < MIN_POINTS or np.ptp(phi) == 0:
        return None
    if np.ptp(t) == 0:
        return 0.0
    return float(spearmanr(phi, t)[0])


# One row per gap with enough in-gap tree points: their arrival order along the tree.
def arrival_order_rows(prods, ref):
    nan = float("nan")
    if "tree_position" not in prods:
        return []
    pos, ta = prods["tree_position"], prods["tree_arrival"]
    fill, phi = ref["tree_fill"], ref["tree_phi"]
    piece = point_pieces(ref) if "tree_node" in ref else None
    gap = (gap_of(fill, ref["gap_ends"])[1] if "gap_ends" in ref
           else np.asarray(fill, int))           # every native frame an end
    rows = []
    for f in np.unique(gap[gap >= 1]):
        sel = (gap == f) & np.isfinite(pos)
        if sel.sum() < MIN_POINTS:
            continue
        row = {"fill": int(f), "order_rho": nan, "order_points": 0}
        if piece is not None:
            rs, ws = [], []
            for pc in np.unique(piece[sel & (piece >= 0)]):
                o = sel & (piece == pc) & np.isfinite(phi) & np.isfinite(ta)
                r = order_rho(phi[o], ta[o])
                if r is not None:
                    rs.append(r)
                    ws.append(int(o.sum()))
            if ws:
                row.update(order_rho=float(np.average(rs, weights=ws)),
                           order_points=int(sum(ws)))
        rows.append(row)
    return rows


# The tree arrival order pooled over the gaps, each gap weighted by its points.
def arrival_order(prods, ref):
    rho = [(r["order_points"], r["order_rho"]) for r in arrival_order_rows(prods, ref)
           if r["order_points"] > 0]
    if not rho:
        return float("nan")
    w = np.array([n for n, _ in rho], float)
    return float(np.sum(w * np.array([v for _, v in rho])) / w.sum())


# The gaps scored for change: from the frame before arrival to the last arterial frame.
def change_window(ref):
    clock = np.asarray(ref["clock"], float)
    arrival = int(ref["arrival"])
    end_s = float(ref.get("arterial_end_s", clock[-1]))
    last = int(np.argmin(np.abs(clock - end_s)))
    start = max(arrival - 1, 0)
    ends = gap_ends(ref)
    return [(int(lo), int(hi),
             "arrival" if lo < arrival <= hi else "arterial")
            for lo, hi in zip(ends[:-1], ends[1:])
            if hi > start and lo < last]


# Each artery pixel's fill frame (first arterial frame at half its arterial peak), -1 under noise.
def artery_fill(ref):
    nat = np.asarray(ref["artery_native"], np.float32)
    arterial = np.asarray(ref["arterial_frames"], int)
    if not len(arterial):
        return np.full(nat.shape[1], -1)
    v = nat[arterial]
    peak = v.max(0)
    reached = v >= 0.5 * peak[None]
    fill = arterial[np.argmax(reached, axis=0)]
    return np.where(peak >= NOISE_K * float(ref["sigma"]), fill, -1)


# The artery pixels newly filled in a gap with a rise over noise, and the data's change over it.
def scored_pixels(ref, gap, fill=None):
    nat = np.asarray(ref["artery_native"], np.float32)
    total = nat[gap[1]] - nat[gap[0]]
    fill = artery_fill(ref) if fill is None else fill
    new = (fill > gap[0]) & (fill <= gap[1])
    return new & (total >= NOISE_K * float(ref["sigma"])), total


# Front index of per-step changes (K, N): 0 when all change at once, 1 for a moving band.
def index_of_changes(d):
    d = np.asarray(d, np.float64)
    K, N = d.shape
    a, a2 = d.sum(1), (d ** 2).sum(1)
    if K < 2 or not N or a.sum() <= 0:
        return float("nan")
    pr = np.where(a2 > 0, a ** 2 / (N * np.where(a2 > 0, a2, 1)), 1.0)
    fi = (1 - float(np.sum(a / a.sum() * pr))) / (1 - 1 / K)
    return float(np.clip(fi, 0.0, 1.0))


# Each tree point's piece: the root branch its node hangs from, -1 without a node.
def point_pieces(ref):
    node = np.asarray(ref["tree_node"], int)
    br = np.asarray(ref["tree_node_branch"], int)
    parent = np.asarray(ref["tree_parent"], int)
    top = np.arange(len(parent))
    for _ in range(len(parent)):
        up = parent[top] >= 0
        if not up.any():
            break
        top[up] = parent[top[up]]
    out = np.full(len(node), -1)
    ok = node >= 0
    b = br[node[ok]]
    out[ok] = np.where(b >= 0, top[np.maximum(b, 0)], -1)
    return out


# Median over each tree point's pixels of values given at flat pixel indices.
def point_medians(values, flat, ref):
    n = int(np.prod(ref["grid"]))
    values = np.asarray(values, np.float64)
    lead = values.shape[:-1]
    full = np.full(lead + (n,), np.nan)
    full[..., flat] = values
    starts = np.asarray(ref["tree_starts"], int)
    tv = full[..., np.asarray(ref["tree_flat"], int)]
    out = np.full(lead + (len(starts),), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices
        for k, g in enumerate(np.split(tv, starts[1:], axis=-1)):
            if np.isfinite(g).any():
                out[..., k] = np.nanmedian(g, axis=-1)
    return out


# (tree front index, tree points used) of a gap's samples on the tree points.
def tree_front(s, total, flat, ref):
    nan = float("nan")
    if "tree_starts" not in ref or not len(ref["tree_starts"]):
        return nan, 0
    d = np.abs(np.diff(np.asarray(s, np.float64), axis=0)
               / np.asarray(total, np.float64)[None])
    dp = point_medians(d, flat, ref)                      # (K, P)
    has = np.isfinite(dp).all(0)
    if not has.any():
        return nan, 0
    dp = dp[:, has]
    if dp.sum(1).sum() <= 0:
        return nan, 0
    return index_of_changes(dp), int(dp.shape[1])


# (tree front index, tree points used) of one method in gap (lo, hi); NaN with too few pixels.
def gap_change(prods, ref, gap, fill=None, min_pixels=100):
    keep, total = scored_pixels(ref, gap, fill)
    flat = np.asarray(ref["artery_flat"], int)[keep]
    total = total[keep]
    lo, hi = ref["clock"][gap[0]], ref["clock"][gap[1]]                # the gap's samples, both ends
    idx = np.flatnonzero((ref["times"] >= lo - 1e-9) & (ref["times"] <= hi + 1e-9))
    s = np.asarray(prods["artery_curves"], np.float32)[idx][:, keep]
    if len(flat) < min_pixels:
        return float("nan"), 0
    return tree_front(s, total, flat, ref)


# One row per scored gap with its times and tree front index.
def front_index_rows(prods, ref):
    fill = artery_fill(ref)
    return [gap_row(ref, (lo, hi), phase,
                    *gap_change(prods, ref, (lo, hi), fill))
            for lo, hi, phase in change_window(ref)]


# The row of gap (lo, hi).
def gap_row(ref, gap, phase, tree_front_index, width_points):
    clock = np.asarray(ref["clock"], float)
    lo, hi = gap
    return {"lo": lo, "hi": hi, "offset": lo - int(ref["arrival"]),
            "phase": phase, "t_lo": float(clock[lo]), "t_hi": float(clock[hi]),
            "gap_s": float(clock[hi] - clock[lo]),
            "tree_front_index": tree_front_index, "width_points": width_points}


# The tree front index over the gaps, weighted by the tree points each uses.
def pooled_front_index(rows):
    v = [(r["tree_front_index"], r["width_points"]) for r in rows
         if np.isfinite(r["tree_front_index"]) and r["width_points"] > 0]
    if not v:
        return float("nan")
    return float(np.average([x for x, _ in v], weights=[w for _, w in v]))
