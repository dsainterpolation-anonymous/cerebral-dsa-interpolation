"""A run's artery maps on the model grid, from its per-frame vessel masks and phases:
artery mask, fill times, and pieces and their roots.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation,
                           distance_transform_edt, find_objects)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata
from skimage.graph import MCP_Geometric
from skimage.measure import label, regionprops
from skimage.morphology import disk, skeletonize

from src import phases
from src.data import (TEXT_PAD, burned_in_text, clipped_zeros, frame_row, masked_overlay,
                      resize_stack, zero_means)

DEFAULTS = {"min_piece_px": 20, "start_frac": 0.1, "max_candidates": 200,
            "closing_radius": 1, "root_tie": 0.01, "end_px": 5, "edge_px": 2,
            "stretch_px": 10, "bottom_px": 10, "border_px": 2}
FILL_SHARE = 0.5        # a pixel fills at this share of its own peak
INTENSITY_NOISE_K = 5.0  # T_int: a peak of at least this many noise sigmas
STEPS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]

# settings given on the reference grid: lengths and areas in grid pixels
GRID_LENGTHS = ("closing_radius", "end_px", "edge_px",
                "stretch_px", "bottom_px", "border_px")
GRID_AREAS = ("min_piece_px",)


# DEFAULTS with overrides, pixel-counted settings scaled from the reference grid by `scale`.
def settings(scale=1.0):
    out = dict(DEFAULTS)
    if scale != 1.0:
        for k in GRID_LENGTHS:
            out[k] = max(int(round(out[k] * scale)), 1 if out[k] else 0)
        for k in GRID_AREAS:
            out[k] = max(int(round(out[k] * scale * scale)),
                         1 if out[k] else 0)
    out["grid_scale"] = float(scale)
    return out


# ----------------------------- masks on the grid -----------------------------


# The folder of the per-frame vessel masks (data.vessel_masks, relative to data.root).
def vessel_mask_dir(dcfg):
    rel = dcfg.get("vessel_masks")
    if not rel:
        raise ValueError("data.vessel_masks is not set: the folder of the "
                         "per-frame vessel masks")
    p = Path(rel)
    return p if p.is_absolute() else Path(dcfg["root"]) / p


# Native pixels exactly zero in a used frame (text, outside the field), widened, plus letters.
def burned_in(raw, used):
    ref = np.asarray(raw)[..., np.asarray(used, int)]
    text = (ref == 0).any(-1) & ~clipped_zeros(ref)
    if TEXT_PAD:
        text = binary_dilation(text, iterations=TEXT_PAD)
    return text | burned_in_text(ref)




# Burned-in text of one view on the model grid; any grid pixel partly on text counts.
def text_mask(dcfg, raw, used, shape, threshold=1e-6):
    if zero_means(dcfg["zero_pixels"]) == "contrast":
        text = masked_overlay(raw, np.asarray(used, int))
        if TEXT_PAD:
            text = binary_dilation(text, iterations=TEXT_PAD)
    else:
        text = burned_in(raw, used)
    return masks_to_grid(text[..., None], shape, threshold)[0]


# Native vessel masks (H, W, T) of every frame, checked against the frames' shape.
def read_masks(dcfg, subject, view, shape):
    label = frame_row(dcfg["frame_times"], subject, view).get("label") or view
    path = vessel_mask_dir(dcfg) / f"{subject}_{label}.nii.gz"
    if not path.exists():
        raise FileNotFoundError(f"no vessel masks {path}")
    stack = np.squeeze(np.asarray(nib.load(str(path)).dataobj))
    if stack.shape != tuple(shape):
        raise ValueError(f"{path} is {stack.shape}, the run's frames are {tuple(shape)}")
    return stack > 0


# Native (H, W, T) masks resized to the grid as (T, h, w) bool.
def masks_to_grid(stack, size, threshold=0.25):
    x = (np.asarray(stack) > 0).astype(np.float32)
    return np.moveaxis(resize_stack(x, tuple(size)), -1, 0) >= threshold


# Each grid pixel's largest native vessel radius over the given frames (mm with spacing).
def native_radius(stack, frames, size, spacing=None):
    union = np.asarray(stack)[..., np.asarray(frames, int)].any(-1)
    step = (1.0, 1.0) if spacing is None else tuple(float(x)
                                                    for x in spacing)
    d = distance_transform_edt(union, sampling=step)
    d = np.where(union, np.maximum(d - 0.5 * float(np.mean(step)), 0.0), 0.0)
    (H, W), (h, w) = union.shape, tuple(size)
    rows = np.broadcast_to(((np.arange(H) * h) // H)[:, None], (H, W))
    cols = np.broadcast_to(((np.arange(W) * w) // W)[None, :], (H, W))
    out = np.zeros((h, w))
    np.maximum.at(out, (rows, cols), d)
    return out


# M_raw closed with a disk, M_raw itself always kept.
def closed(m_raw, radius=1):
    return binary_closing(m_raw, structure=disk(radius)) | m_raw


# How much going straight across a closing blob saves against the way round its part.
def shortcut_saving(rlab, part, box, ring, window, shortcut_samples=8):
    r0, r1, c0, c1 = box
    h, w = rlab.shape
    R0, R1 = ((0, h) if window is None
              else (max(r0 - window, 0), min(r1 + window, h)))
    C0, C1 = ((0, w) if window is None
              else (max(c0 - window, 0), min(c1 + window, w)))
    cost = np.where(rlab[R0:R1, C0:C1] == part, 1.0, np.inf)
    rr, cc = np.nonzero(ring)
    rr, cc = rr + r0 - R0, cc + c0 - C0
    best = 0.0
    graph = MCP_Geometric(cost)         # built once, searched from each sample
    for k in range(0, len(rr), max(1, len(rr) // shortcut_samples)):
        dist, _ = graph.find_costs([(rr[k], cc[k])])
        d = dist[rr, cc] - np.hypot(rr - rr[k], cc - cc[k])
        if not np.isfinite(d).all():
            return (shortcut_saving(rlab, part, box, ring, None)
                    if window is not None else np.inf)
        best = max(best, float(d.max()))
    return best


# The closing's blobs that cut a corner of one vessel part (shortcuts, to be dropped).
def closing_shortcuts(m_raw, m_closed, min_px, radius, spacing=None, shortcut_mm=2.0,
                      shortcut_radii=3.0, shortcut_window=10):
    raw = np.asarray(m_raw, bool)
    mm = float(np.sqrt(np.prod(spacing))) if spacing is not None else None
    limit = shortcut_mm / mm if mm else shortcut_radii * radius
    window = int(shortcut_window * radius)
    rlab = label(raw, connectivity=2)
    speck = (np.bincount(rlab.ravel()) < min_px)[rlab] & raw
    alab = label(np.asarray(m_closed, bool) & ~raw, connectivity=2)
    out = np.zeros(raw.shape, bool)
    eight = np.ones((3, 3), bool)
    for i, sl in enumerate(find_objects(alab), start=1):
        if sl is None:
            continue
        r0, r1 = max(sl[0].start - 1, 0), min(sl[0].stop + 1, raw.shape[0])
        c0, c1 = max(sl[1].start - 1, 0), min(sl[1].stop + 1, raw.shape[1])
        blob = alab[r0:r1, c0:c1] == i
        ring = (binary_dilation(blob, eight) & raw[r0:r1, c0:c1]
                & ~speck[r0:r1, c0:c1])
        parts = set(np.unique(rlab[r0:r1, c0:c1][ring])) - {0}
        if len(parts) != 1:
            continue
        gain = shortcut_saving(rlab, parts.pop(), (r0, r1, c0, c1), ring,
                               window)
        if gain > limit:
            out[r0:r1, c0:c1] |= blob
    return out


# The closing's patches that join two parts of M_raw or fill a hole.
def kept_patches(added, m_raw):
    parts = label(m_raw, connectivity=2)
    patches = label(added, connectivity=2)
    h, w = m_raw.shape
    keep = np.zeros(added.shape, bool)
    for r in regionprops(patches):
        r0, c0, r1, c1 = r.bbox
        a, b = max(r0 - 2, 0), max(c0 - 2, 0)
        box = patches[a:r1 + 2, b:c1 + 2] == r.label
        beside = binary_dilation(box, np.ones((3, 3), bool)) & ~box
        edge = binary_dilation(box) & ~box
        near = parts[a:r1 + 2, b:c1 + 2][beside]
        joins = len(np.unique(near[near > 0])) >= 2
        inside = r0 > 0 and c0 > 0 and r1 < h and c1 < w
        hole = inside and bool(m_raw[a:r1 + 2, b:c1 + 2][edge].all())
        if joins or hole:
            keep[r.coords[:, 0], r.coords[:, 1]] = True
    return keep


# Vessel radius with each kept closing patch given the narrowest radius it joins.
def radius_across_closing(width, kept, skel, reach, m_raw):
    width = np.asarray(width, float)
    out = width.copy()
    parts = label(m_raw, connectivity=2)
    patches = label(kept, connectivity=2)
    near = np.ones((2 * reach + 1, 2 * reach + 1), bool)
    eight = np.ones((3, 3), bool)
    for p in regionprops(patches):
        r0, c0, r1, c1 = p.bbox
        a, b = max(r0 - reach - 1, 0), max(c0 - reach - 1, 0)
        sl = (slice(a, r1 + reach + 1), slice(b, c1 + reach + 1))
        box = patches[sl] == p.label
        w, part, sk = width[sl], parts[sl], skel[sl]
        ring = binary_dilation(box, eight) & ~box
        zone = binary_dilation(box, near) & ~box
        sides = []
        for t in np.unique(part[ring & (part > 0)]):
            ridge = w[zone & sk & (part == t) & (w > 0)]
            if not len(ridge):
                ridge = w[ring & (part == t)]
            if len(ridge):
                sides.append(float(ridge.max()))
        out[p.coords[:, 0], p.coords[:, 1]] = min(sides) if sides else 0.0
    return out


# Piece labels: connected components of M_closed with at least min_px M_raw pixels.
def pieces(m_closed, m_raw, min_px):
    lab = label(m_closed, connectivity=2)
    out = np.zeros(lab.shape, int)
    k = 0
    for i in range(1, lab.max() + 1):
        comp = lab == i
        if (comp & m_raw).sum() >= min_px:
            k += 1
            out[comp] = k
    return out




# M_raw pixels masked in every arterial frame whose intensity never changes.
def static_pixels(masks, frames, m_raw, used, arterial, static_change=1e-6):
    used = np.asarray(used, int)
    art = np.asarray(arterial, int)
    always = np.all(masks[art], axis=0) if len(art) else np.zeros_like(m_raw)
    f = np.asarray(frames, float)[used]
    return m_raw & always & ((f.max(0) - f.min(0)) < static_change)


# Each pixel's first arterial frame at half its own peak, -1 without a clear peak.
def intensity_first(frames, arterial, m_raw, level, sigma,
                    share=FILL_SHARE, noise_k=INTENSITY_NOISE_K):
    arterial = np.asarray(arterial, int)
    m_raw = np.asarray(m_raw, bool)
    out = np.full(m_raw.shape, -1)
    if not len(arterial) or not m_raw.any():
        return out
    c = np.asarray(frames, float)[arterial][:, m_raw] - float(level)
    peak = c.max(0)
    hit = c >= share * peak[None]
    ok = (peak >= noise_k * float(sigma)) & hit.any(0)
    out[m_raw] = np.where(ok, arterial[np.argmax(hit, axis=0)], -1)
    return out


# The time (s) each pixel first reaches half its peak, interpolated between frames.
def intensity_fill(frames, window, pixels, level, sigma, clock,
                   share=FILL_SHARE, noise_k=INTENSITY_NOISE_K):
    w = np.asarray(window, int)
    pixels = np.asarray(pixels, bool)
    sec = np.full(pixels.shape, np.nan)
    if not len(w) or not pixels.any():
        return sec
    c = np.asarray(frames, float)[w][:, pixels] - float(level)   # (F, N)
    peak = c.max(0)
    target = share * peak
    first = np.argmax(c >= target[None], axis=0)
    prev = np.maximum(first - 1, 0)
    j = np.arange(c.shape[1])
    c0, c1 = c[prev, j], c[first, j]
    frac = np.where(first > 0, np.clip((target - c0)
                                       / np.maximum(c1 - c0, 1e-12), 0, 1),
                    0.0)
    t = np.asarray(clock, float)[w]
    ok = peak >= noise_k * float(sigma)
    sec[pixels] = np.where(ok, t[prev] + frac * (t[first] - t[prev]), np.nan)
    return sec


# Whether fill times can order a piece: two distinct values, or enough spread.
def has_timing(t, spread=None):
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    if spread is None:
        return len(np.unique(t)) >= 2
    return len(t) >= 3 and (np.percentile(t, 90) - np.percentile(t, 10)
                            >= spread)


# The pixels filled by the first frame by which start_frac of them have filled.
def first_filled(t_index, arterial, m_raw, start_frac):
    total = max(int(m_raw.sum()), 1)
    filled = m_raw & (t_index >= 0)
    cover = [(int(t), int((filled & (t_index <= t)).sum())) for t in arterial]
    k_s = next((t for t, a in cover if a >= start_frac * total),
               max(cover, key=lambda c: c[1])[0])
    return filled & (t_index <= k_s)


# ---------------------------- centreline distance ----------------------------


# The radius at each skeleton pixel, floored at a share of the median.
def skeleton_radius(skel, resistance, radius_floor=0.05):
    rr, cc = np.nonzero(skel)
    radius = np.asarray(resistance, float)[rr, cc]
    pos = radius[radius > 0]
    floor = radius_floor * (np.median(pos) if len(pos) else 1.0)
    return np.maximum(radius, floor)


# (node index image, sparse graph) of the skeleton's 8-neighbour steps.
def skeleton_graph(skel, spacing=None, resistance=None):
    sr, sc = (1.0, 1.0) if spacing is None else map(float, spacing)
    node = np.full(skel.shape, -1)
    rr, cc = np.nonzero(skel)
    node[rr, cc] = np.arange(len(rr))
    h, w = skel.shape
    if resistance is not None:
        node_radius = skeleton_radius(skel, resistance)
    rows, cols, vals = [], [], []
    for dr, dc in STEPS:
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        j = np.full(len(rr), -1)
        j[ok] = node[r2[ok], c2[ok]]
        hit = j >= 0
        rows.append(np.arange(len(rr))[hit])
        cols.append(j[hit])
        step = np.full(hit.sum(), np.hypot(dr * sr, dc * sc))
        if resistance is not None:
            r = node_radius
            step = step / (0.5 * (r[np.arange(len(rr))[hit]] + r[j[hit]]))
        vals.append(step)
    n = len(rr)
    graph = coo_matrix((np.concatenate(vals), (np.concatenate(rows),
                                               np.concatenate(cols))),
                       shape=(n, n)).tocsr()
    return node, graph


# The skeleton node nearest each pixel of `region`, -1 outside it.
def nearest_node(region, skel, node):
    _, (ir, ic) = distance_transform_edt(~skel, return_indices=True)
    return np.where(region, node[ir, ic], -1)


# Indices of at most k points spread by farthest-point sampling.
def farthest_points(coords, k):
    coords = np.asarray(coords, float)
    if len(coords) <= k:
        return np.arange(len(coords))
    chosen = [0]
    d = np.hypot(*(coords - coords[0]).T)
    for _ in range(k - 1):
        i = int(d.argmax())
        chosen.append(i)
        d = np.minimum(d, np.hypot(*(coords - coords[i]).T))
    return np.asarray(chosen)


# Spearman correlation of every row of g with t.
def spearman_rows(g, t):
    rg = rankdata(g, axis=1)
    rt = rankdata(t)
    rg = rg - rg.mean(1, keepdims=True)
    rt = rt - rt.mean()
    den = np.sqrt((rg ** 2).sum(1) * (rt ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rg @ rt) / den, np.nan)


# ----------------------------------- roots -----------------------------------


# Whether each candidate is near a skeleton end or the border.
def at_ends(cand, near_p, sk, node, graph, end_px, edge_px, border_px=0):
    h, w = sk.shape
    r, c = cand[:, 0], cand[:, 1]
    e = edge_px + border_px
    edge = (r <= e) | (c <= e) | (r >= h - 1 - e) | (c >= w - 1 - e)
    ends = node[sk & (skeleton_degree(sk) == 1)]
    if not len(ends):
        return edge
    to_end = dijkstra(graph, indices=ends, min_only=True)
    return edge | (to_end[near_p[r, c]] <= end_px)


# (median radius, median fill time) near each candidate along the centreline.
def stretch_features(g, t, r, stretch_px):
    near = g <= stretch_px
    width = np.asarray([np.median(r[k]) for k in near])
    time = np.full(len(near), np.nan)
    for i, k in enumerate(near):
        v = t[k][np.isfinite(t[k])]
        if len(v):
            time[i] = np.median(v)
    return width, time


# The skeleton end nearest a node without crossing a junction, within reach; None without.
def branch_start(sk, node, graph, at, reach):
    deg = skeleton_degree(sk)
    rc = np.argwhere(node >= 0)
    degree = np.zeros(len(rc), int)
    degree[node[rc[:, 0], rc[:, 1]]] = deg[rc[:, 0], rc[:, 1]]
    if degree[at] == 1:
        return at
    best, seen = None, {at: 0.0}
    todo = [(0.0, at)]
    while todo:
        todo.sort()
        dist, n = todo.pop(0)
        if dist > reach:
            break
        if degree[n] == 1:
            best = n
            break
        if degree[n] >= 3 and n != at:
            continue                         # never across a junction
        row = graph[n]
        for m, w in zip(row.indices, row.data):
            m = int(m)
            nd = dist + float(w)
            if nd < seen.get(m, np.inf):
                seen[m] = nd
                todo.append((nd, m))
    return best


# The bridge line and its radius for the tree file.
def bridge_arrays(res, shape):
    b = res.get("bridge")
    if b is None:
        return dict(bridge=np.zeros(shape, bool),
                    bridge_radius=np.zeros(shape))
    return dict(bridge=np.asarray(b["line"], bool),
                bridge_radius=np.asarray(b["radius"], float))


# The label of the piece with the most timed pixels (0 without one).
def largest_piece(piece, timed):
    sizes = np.bincount(np.where(timed, piece, 0).ravel(),
                        minlength=int(piece.max()) + 1)[1:]
    if not len(sizes) or sizes.max() == 0:
        return 0
    return int(np.argmax(sizes)) + 1


# The label of the piece reaching lowest as displayed (0 without one).
def lowest_piece(piece, timed, min_px):
    sizes = np.bincount(np.where(timed, piece, 0).ravel(),
                        minlength=int(piece.max()) + 1)
    ok = [p for p in range(1, int(piece.max()) + 1) if sizes[p] >= min_px]
    if not ok:
        return 0
    return max(ok, key=lambda p: (np.flatnonzero((piece == p).any(0)).max(),
                                  sizes[p]))


# Whether a region reaches the image's bottom edge as displayed.
def touches_bottom(region, cfg):
    b = int(cfg["border_px"]) + int(cfg["edge_px"])
    return bool(np.asarray(region, bool)[:, region.shape[1] - 1 - b:].any())


# The lowest skeleton end reachable from a node without crossing a junction.
def lowest_start(sk, node, graph, at, reach):
    deg = skeleton_degree(sk)
    rc = np.argwhere(node >= 0)
    pos = np.zeros((len(rc), 2), int)
    pos[node[rc[:, 0], rc[:, 1]]] = rc
    degree = np.zeros(len(rc), int)
    degree[node[rc[:, 0], rc[:, 1]]] = deg[rc[:, 0], rc[:, 1]]
    seen, todo, found = {at: 0.0}, [(0.0, at)], []
    while todo:
        todo.sort()
        dist, n = todo.pop(0)
        if dist > reach:
            break
        if degree[n] == 1:
            found.append(n)
            continue
        if degree[n] >= 3 and n != at:
            continue                         # never across a junction
        row = graph[n]
        for m, w in zip(row.indices, row.data):
            m = int(m)
            nd = dist + float(w)
            if nd < seen.get(m, np.inf):
                seen[m] = nd
                todo.append((nd, m))
    if not found:
        return None
    return max(found, key=lambda k: (pos[k][1], -seen[k]))


# The grid pixels of the straight line from a to c.
def line_pixels(a, c):
    n = int(np.ceil(np.hypot(*(np.asarray(c) - np.asarray(a))))) + 1
    return np.round(np.linspace(a, c, max(n, 2))).astype(int)


# The bridge joining a stub below the largest piece to it, or None without a break.
def bridge_break(piece, m_raw, static, skel, width, frames, used, arterial,
                 cfg, bridge_eps=0.05, bridge_text=0.5, bridge_wide=75, bridge_side=75,
                 bridge_up=100, bridge_down=10):
    timed = m_raw & ~static
    h, w = piece.shape
    sizes = np.bincount(np.where(timed, piece, 0).ravel(),
                        minlength=int(piece.max()) + 1)
    ok = [p for p in range(1, int(piece.max()) + 1)
          if sizes[p] >= cfg["min_piece_px"]]
    if not ok:
        return None
    tree = max(ok, key=lambda p: sizes[p])
    low = {p: int(np.flatnonzero((piece == p).any(0)).max()) for p in ok}
    touch = {p: touches_bottom(piece == p, cfg) for p in ok}
    lowest = max(ok, key=lambda p: (low[p], sizes[p]))
    stubs = [p for p in ok if p != tree and touch[p] and low[p] > low[tree]]
    if touch[tree] or tree == lowest or not stubs:
        return None
    minip = np.asarray(frames)[np.asarray(arterial, int)].max(0)
    # pixels exactly zero in a frame used: burned-in text, no contrast to
    # read, passable at half the vessel's contrast
    text = (np.asarray(frames)[np.asarray(used, int)] == 0).any(0)
    best = None
    for stub in stubs:
        s_on, t_on = (piece == stub) & m_raw, (piece == tree) & m_raw
        c = np.clip(minip / np.median(minip[s_on | t_on]), 0, 1)
        cost = 1.0 / (c + bridge_eps)
        cost[text] = 1.0 / (bridge_text + bridge_eps)
        ws = s_on & (width >= np.percentile(width[s_on], bridge_wide))
        wt = t_on & (width >= np.percentile(width[t_on], bridge_wide))
        rr, cc = np.nonzero(s_on)
        side, up, down = (int(round(x * cfg["grid_scale"]))
                          for x in (bridge_side, bridge_up, bridge_down))
        r0, r1 = max(rr.min() - side, 0), min(rr.max() + side, h)
        c0, c1 = max(cc.min() - up, 0), min(cc.max() + down, w)
        mcp = MCP_Geometric(cost[r0:r1, c0:c1])
        acc, _ = mcp.find_costs(np.argwhere(ws[r0:r1, c0:c1]).tolist())
        ends = np.argwhere(wt[r0:r1, c0:c1])
        if not len(ends):
            continue
        k = int(np.argmin(acc[ends[:, 0], ends[:, 1]]))
        total = float(acc[ends[k, 0], ends[k, 1]])
        if not np.isfinite(total):
            continue
        path = np.asarray(mcp.traceback(tuple(ends[k]))) + [r0, c0]
        if best is None or total < best[0]:
            best = (total, stub, path, float(np.median(width[ws])),
                    float(np.median(width[wt])))
    if best is None:
        return None
    _, stub, path, r_s, r_t = best
    from scipy.spatial import cKDTree
    sk_s = np.argwhere(skel & (piece == stub))
    sk_t = np.argwhere(skel & (piece == tree))
    a = sk_s[cKDTree(sk_s).query(path[0])[1]]
    e = sk_t[cKDTree(sk_t).query(path[-1])[1]]
    pts = np.concatenate([line_pixels(a, path[0]), path, line_pixels(path[-1], e)])
    _, idx = np.unique(pts, axis=0, return_index=True)
    pts = pts[np.sort(idx)]
    crossed = sorted(set(int(x) for x in piece[pts[:, 0], pts[:, 1]])
                     - {0, stub, tree})
    merged = piece.copy()
    merged[np.isin(piece, [stub, *crossed])] = tree
    line = np.zeros(piece.shape, bool)
    line[pts[:, 0], pts[:, 1]] = True
    new = line & ~skel
    merged[new] = tree                          # the line inside its piece
    radius = np.zeros(piece.shape)
    for (pr, pc), f in zip(pts, np.linspace(0, 1, len(pts))):
        if new[pr, pc]:
            radius[pr, pc] = (1 - f) * r_s + f * r_t
    return dict(piece=merged, skeleton=skel | line, line=new, radius=radius,
                stub=stub, tree=tree, crossed=crossed)


# Each kept piece's root ({root, no_timing}), by anatomy or by fill order.
def piece_roots(piece, m_raw, m_start, t_first, skel, max_candidates,
                root_tie=0.01, static=None, cfg=None, radius=None,
                t_start=None, spread=None):
    static = np.zeros(piece.shape, bool) if static is None else static
    if radius is None:
        radius = distance_transform_edt(piece > 0)
    t_start = t_first if t_start is None else t_start
    node, graph = skeleton_graph(skel)
    rows = []
    none = {"root": None, "no_timing": True}
    timed = m_raw & ~static
    largest = largest_piece(piece, timed)
    lowest = lowest_piece(piece, timed, cfg["min_piece_px"])
    to_largest = (distance_transform_edt(piece != largest) if largest
                  else np.zeros(piece.shape))
    b = int(cfg["border_px"])
    inner = np.zeros(piece.shape, bool)
    inner[b:piece.shape[0] - b, b:piece.shape[1] - b] = True
    for p in range(1, piece.max() + 1):
        region = piece == p
        sk = skel & region
        raw = region & timed
        t = t_first[raw]
        ts = t_start[raw]
        if not sk.any():                       # too small to thin
            rows.append(dict(none))
            continue
        near_p = nearest_node(region, sk, node)
        # anatomy for the largest piece, a piece the inflow enters from the
        # bottom edge, and the lowest piece; the fill order for the rest
        rule = ("upstream" if (p == largest or p == lowest
                               or touches_bottom(region, cfg))
                else "fragment")
        pool = raw & inner
        cand = np.argwhere(m_start & region & ~static & inner)
        if not len(cand) and np.isfinite(t_start[pool]).any():
            cand = np.argwhere(pool & (t_start
                                       == np.nanmin(t_start[pool])))
        if not len(cand) and np.isfinite(t_first[pool]).any():
            cand = np.argwhere(pool & (t_first
                                       == np.nanmin(t_first[pool])))
        if not len(cand):         # nothing timed inside the border
            rows.append(dict(none))
            continue
        if int(raw.sum()) < cfg["min_piece_px"]:
            # mostly static: too few pixels of its own to root a tree on
            rows.append(dict(none))
            continue
        no_timing = not has_timing(
            t, spread.get(p) if isinstance(spread, dict) else spread)
        if not no_timing:
            end = at_ends(cand, near_p, sk, node, graph, cfg["end_px"],
                             cfg["edge_px"], cfg["border_px"])
            if end.any():
                cand = cand[end]
        cand = cand[farthest_points(cand, max_candidates)]
        row = {**none, "no_timing": no_timing}
        if not row["no_timing"]:
            src = near_p[cand[:, 0], cand[:, 1]]
            dist = dijkstra(graph, indices=src)
            g = dist[:, near_p[raw]]
            ok = np.isfinite(g).all(0)         # the piece's skeleton is one
            ok &= np.isfinite(t)               # pixels with a fill time
            depth = g[:, ok].mean(1)
            if rule == "upstream":
                wid, _ = stretch_features(g, ts, radius[raw],
                                          cfg["stretch_px"])
                low = cand[:, 1]
                band = low >= low.max() - cfg["bottom_px"]
                # the widest of the band; ties to the lowest, the nearest
                # another piece, then the farthest from the piece's pixels
                top = np.flatnonzero(band & (wid >= wid[band].max() - 1e-9))
                top = top[low[top] == low[top].max()]
                if len(top) > 1:
                    other = (piece > 0) & (piece != p)
                    if other.any():
                        gap_o = distance_transform_edt(~other)[
                            cand[top, 0], cand[top, 1]]
                        top = top[gap_o <= gap_o.min() + 1e-9]
                best = int(top[np.argmax(depth[top])])
            else:
                _, time = stretch_features(g, ts, radius[raw],
                                           cfg["stretch_px"])
                has = ok & np.isfinite(ts)
                by_time = spearman_rows(g[:, has], ts[has])
                by_time = np.where(np.isnan(by_time), -np.inf, by_time)
                tied = by_time >= by_time.max() - root_tie
                when = np.where(np.isfinite(time), time, np.inf)
                tied &= when <= when[tied].min() + 1e-9
                gap = to_largest[cand[:, 0], cand[:, 1]]
                idx = np.flatnonzero(tied)
                best = int(idx[np.argmin(gap[idx])])
            root = cand[best]
            # the start: the branch's own end, by anatomy the lowest
            # reachable, by the fill order the nearest
            start = (lowest_start if rule == "upstream" else branch_start)(
                sk, node, graph, int(near_p[root[0], root[1]]),
                cfg["end_px"] + cfg["border_px"] + cfg["edge_px"])
            if start is not None:
                root = np.argwhere(node == start)[0]
            row.update(root=root)
        rows.append(row)
    return rows


# --------------------------------- skeleton ---------------------------------


# The number of skeleton neighbours of each skeleton pixel.
def skeleton_degree(skel):
    pad = np.pad(skel, 1).astype(int)
    h, w = skel.shape
    deg = sum(pad[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] for dr, dc in STEPS)
    return np.where(skel, deg, 0)


# (junction clusters, stretches between them) of a skeleton.
def skeleton_parts(skel, junctions=None):
    skel = np.asarray(skel, bool)
    deg = skeleton_degree(skel)
    junc = skel & (deg >= 3)
    if junctions is not None:
        junc |= skel & np.asarray(junctions, bool)
    return label(junc, connectivity=2), label(skel & ~junc, connectivity=2)


# ---------------------------------- a run ----------------------------------


# The maps the tree file keeps (none for a skipped run).
def maps_to_arrays(res):
    if res["skipped"]:
        return {}
    pr = res["piece_rows"]
    return dict(
        m_raw=res["m_raw"], m_closed=res["m_closed"], static=res["static"],
        piece=res["piece"], t_tree=res["t_tree"], skeleton=res["skeleton"],
        root=np.asarray([r["root"] if r["root"] is not None else (-1, -1)
                         for r in pr], int).reshape(-1, 2),
        no_timing=np.asarray([r["no_timing"] for r in pr], bool),
        radius=res["radius"],
        **bridge_arrays(res, np.asarray(res["piece"]).shape))


# All the artery maps of one view of one run.
def build_maps(frames, fov, masks, clock, use=None, cfg=None,
          radius=None, spacing=None, text=None, fill_spread_s=0.1):
    n = len(frames)
    arrival = phases.mask_arrival(masks, use, text)
    first = int(np.arange(n)[0] if use is None else np.asarray(use)[0])
    phase = phases.find_blush_frame(frames, fov, first if arrival is None else arrival,
                                            use=use, scale=cfg["grid_scale"])
    if arrival is None:
        arterial, post, blush = np.array([], int), np.array([], int), phase["blush_frame"]
    else:
        arterial, post, blush = phases.arterial_frames(phase, n, arrival, use)
    out = {"arterial_frames": arterial, "blush_frame": blush, "skipped": None,
           "arrival": arrival}
    if arrival is None or not len(arterial):
        out["skipped"] = "no_contrast"
        return out
    m_raw = np.zeros(frames.shape[1:], bool)
    for t in arterial:
        m_raw |= masks[int(t)]
    if not m_raw.any():
        out["skipped"] = "empty_mask"
        return out
    m_closed = closed(m_raw, cfg["closing_radius"])
    # the patches joining parts or filling holes, less the shortcuts among
    # them (the rest only smooth the edge)
    joins = kept_patches(m_closed & ~m_raw, m_raw)
    short = closing_shortcuts(m_raw, m_raw | joins, cfg["min_piece_px"],
                              cfg["closing_radius"], spacing)
    kept = joins & ~short
    m_closed = m_raw | kept
    piece = pieces(m_closed, m_raw, cfg["min_piece_px"])
    used = np.arange(n) if use is None else np.asarray(use, int)
    # a pixel masked and unchanged in every arterial frame cannot be contrast arriving
    static = static_pixels(masks, frames, m_raw, used, arterial)
    if text is not None:
        static = static | (m_raw & np.asarray(text, bool))
    timed = m_raw & ~static                  # the pixels whose timing counts
    level = phase["no_contrast"]
    t_int = intensity_first(frames, arterial, timed, level["level"],
                            level["sigma"])
    clock = np.asarray(clock, float)
    t_int_s = np.where(t_int >= 0, clock[np.maximum(t_int, 0)]
                       - clock[arrival], np.nan)
    # the tree's fill times; a piece they show filled in one frame takes
    # each pixel's continuous half-rise, when that orders it
    t_tree = t_int_s.astype(float)
    window = np.sort(np.concatenate([arterial, post[:1]])).astype(int)
    t_int_c = intensity_fill(
        frames, window, timed, level["level"], level["sigma"], clock)
    t_int_c = t_int_c - clock[arrival]
    spread = {}
    for p in range(1, int(piece.max()) + 1):
        on = (piece == p) & timed
        spread[p] = None
        if (not has_timing(t_tree[on])
                and has_timing(t_int_c[on], fill_spread_s)):
            t_tree[on] = t_int_c[on]
            spread[p] = fill_spread_s
    m_start = first_filled(t_int, arterial, timed, cfg["start_frac"])
    t_start = t_int_s
    skel = skeletonize(m_closed) & (piece > 0)
    width = (distance_transform_edt(m_closed) if radius is None
             else radius_across_closing(radius(arterial), kept, skel,
                                        cfg["closing_radius"], m_raw))
    # a break below the largest piece: the stub merged into it through a
    # bridge, for connectivity and path only (never a vessel pixel)
    bridge = bridge_break(piece, m_raw, static, skel, width, frames, used,
                          arterial, cfg)
    route = width
    if bridge is not None:
        piece, skel = bridge["piece"], bridge["skeleton"]
        route = np.where(bridge["line"], bridge["radius"], width)
        for gone in (bridge["stub"], *bridge.get("crossed", [])):
            if spread.get(gone) is not None:
                spread[bridge["tree"]] = spread[gone]
            spread[gone] = None
    piece_rows = piece_roots(piece, m_raw, m_start, t_tree, skel,
                             cfg["max_candidates"], cfg["root_tie"], static,
                             cfg, route, t_start, spread)
    out.update(m_raw=m_raw, m_closed=m_closed, static=static, piece=piece,
               t_tree=t_tree, skeleton=skel,
               piece_rows=piece_rows, radius=width, bridge=bridge)
    return out
