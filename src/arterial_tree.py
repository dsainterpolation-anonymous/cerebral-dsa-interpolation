"""The arterial tree of one run, built from its artery maps: the branches, the centerline points along
them, and the point each artery pixel reads; lengths in mm, or grid pixels without spacing.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra

from . import artery_maps
from .data import grid_spacing, native_spacing
from .metrics import TREE_KEYS

ROOT_MM = 5.0           # the root region: phi_mm within this
ROOT_PX = 3.0           # ... or within this many grid pixels, no spacing
LABEL_KEYS = ("n_frames", "m_raw", "static", "arterial_frames", "arrival", "blush_frame")  # labels' maps


# ----------------------------------- tree -----------------------------------


# One piece's tree from its root: junctions by cheapest route, loop stretches hung whole.
def piece_stretch_tree(graph, rr, cc, piece, p, root, s_row, s_col,
                       junction, stretch, fill):
    g = graph.tocsr()
    dist, pred = dijkstra(g, indices=root, return_predecessors=True)
    members = np.flatnonzero(np.isfinite(dist) & (piece[rr, cc] == p))
    mem = set(members.tolist())
    pred = {int(n): int(pred[n]) for n in members if n != root}
    nb = {int(n): [int(m) for m in g.indices[g.indptr[n]:g.indptr[n + 1]]
                   if int(m) in mem] for n in members}
    step = lambda a, b: float(np.hypot((rr[a] - rr[b]) * s_row,
                                       (cc[a] - cc[b]) * s_col))
    groups = {}
    for n in members:
        if stretch[n] > 0 and junction[n] == 0:
            groups.setdefault(int(stretch[n]), []).append(int(n))
    hung = []
    for e, pts in groups.items():
        inside = set(pts)
        inner = {a: [m for m in nb[a] if m in inside] for a in pts}
        start = next((a for a in pts if len(inner[a]) < 2), None)
        if start is None:
            continue
        path, prev, a = [start], None, start
        while True:
            nxt = [m for m in inner[a] if m != prev and m not in path]
            if not nxt:
                break
            prev, a = a, nxt[0]
            path.append(a)
        if len(path) != len(pts):
            continue
        out_of = [m for a in pts for m in nb[a] if m not in inside]
        if any(pred.get(m) in inside for m in out_of):
            continue                          # it feeds a junction: backbone
        ja = [m for m in nb[path[0]] if junction[m] > 0]
        jb = [m for m in nb[path[-1]] if junction[m] > 0]
        if len(path) == 1:
            js = sorted(set(ja), key=lambda m: dist[m])
            if len(js) < 2:
                continue
            ja, jb = [js[0]], [js[-1]]
        if not ja or not jb:
            continue                          # a spur to a skeleton end
        ja = min(ja, key=lambda m: dist[m])
        jb = min(jb, key=lambda m: dist[m])
        k = max(1, min(len(path), max(3, len(path) // 3)))
        fa, fb = fill[path[:k]], fill[path[-k:]]
        fa = np.nanmedian(fa) if np.isfinite(fa).any() else np.nan
        fb = np.nanmedian(fb) if np.isfinite(fb).any() else np.nan
        tie = not (np.isfinite(fa) and np.isfinite(fb) and fa != fb)
        from_a = dist[ja] <= dist[jb] if tie else fa < fb
        chain, at, far = ((path, ja, jb) if from_a
                          else (path[::-1], jb, ja))
        pred[chain[0]] = at
        for x, y in zip(chain[:-1], chain[1:]):
            pred[y] = x
        hung.append((chain[-1], far, tie))
    children = {int(n): [] for n in members}
    for n, q in pred.items():
        children[q].append(n)
    phi = {int(root): 0.0}
    todo = [int(root)]
    while todo:
        a = todo.pop()
        for b in children[a]:
            phi[b] = phi[a] + step(a, b)
            todo.append(b)

    # Lowest common ancestor of two points.
    def lca(a, b):
        seen, x = set(), a
        while x is not None:
            seen.add(x)
            x = pred.get(x)
        x = b
        while x is not None and x not in seen:
            x = pred.get(x)
        return x

    out = []
    for tip, far, tie in hung:
        common = lca(tip, far)
        loop = (phi[tip] + phi[far] - 2 * phi[common] + step(tip, far)
                if common is not None else np.inf)
        out.append((tip, far, tie, loop))
    return children, phi, out


# The tree's branches, parents first: (points, parent branch, junction point).
def decompose(root, children):
    out = []
    todo = [(root, -1, None)]
    while todo:
        start, parent, junction = todo.pop(0)
        nodes, n = [], start
        while True:
            nodes.append(n)
            if len(children[n]) != 1:
                break
            n = children[n][0]
        b = len(out)
        out.append((nodes, parent, junction))
        todo += [(kid, b, nodes[-1]) for kid in children[nodes[-1]]]
    return out


# Append one piece's branches to the branch table and mark their points.
def add_branches(br, branches, phi, p, node_branch, node_phi):
    base = len(br["parent"])
    for nodes, parent, junction in branches:
        b = len(br["parent"])
        parent = -1 if parent < 0 else base + parent
        ref = 0.0 if junction is None else phi[junction]
        for m in nodes:
            node_branch[m] = b
            node_phi[m] = phi[m]
        br["parent"].append(parent)
        br["piece"].append(p)
        br["ref"].append(ref)
        br["junction_s"].append(np.nan if junction is None
                                else phi[junction] - br["ref"][parent])


# The tree with short end branches (spurs) dropped until none is left.
def prune(root, children, phi, radius, s_bar, min_spur, keep=()):
    keep = set(keep)
    kids = {n: list(c) for n, c in children.items()}
    while True:
        drop = []
        for nodes, parent, junction in decompose(root, kids):
            if parent < 0 or kids[nodes[-1]] or nodes[-1] in keep:
                continue
            beyond = phi[nodes[-1]] - phi[junction] - radius[junction] * s_bar
            if beyond < min_spur:
                drop.append((junction, nodes))
        if not drop:
            return kids
        for junction, nodes in drop:
            kids[junction].remove(nodes[0])
            for n in nodes:
                del kids[n]


# Per mask pixel, the path distance inside the mask to the nearest point and its index.
def nearest_sources(mask, points, limit=np.inf):
    node, graph = artery_maps.skeleton_graph(mask)
    dist = np.full(mask.shape, np.inf)
    src = np.full(mask.shape, -1)
    idx = node[points[:, 0], points[:, 1]] if len(points) else np.zeros(0, int)
    on = idx >= 0
    if not on.any():
        return dist, src
    d, _, s = dijkstra(graph, indices=idx[on], min_only=True,
                       return_predecessors=True, limit=limit)
    of = np.full(graph.shape[0], -1)
    of[idx[on]] = np.flatnonzero(on)
    rr, cc = np.nonzero(mask)
    ok = s >= 0
    dist[rr[ok], cc[ok]] = d[ok]
    src[rr[ok], cc[ok]] = of[s[ok]]
    return dist, src


# The radius the routes read: the maps' radius, the bridge's along a bridge line.
def route_radius(z):
    if "radius" not in z:
        return None
    r = np.asarray(z["radius"], float)
    line = np.asarray(z["bridge"], bool)
    return np.where(line, np.asarray(z["bridge_radius"], float), r)


# Each skeleton point's median fill time over the pixels nearest it.
def node_times(near, region, t_first, n):
    px = region & (near >= 0) & np.isfinite(t_first)
    nn, tf = near[px], t_first[px]
    order = np.argsort(nn, kind="stable")
    nn, tf = nn[order], tf[order]
    med = np.full(n, np.nan)
    if len(nn):
        u, start = np.unique(nn, return_index=True)
        for k, a, b in zip(u, start, list(start[1:]) + [len(nn)]):
            med[k] = np.median(tf[a:b])
    return med


# Each thin child's junction, points inside the junction's disk and first point beyond.
def thin_starts(root, kids, phi, radius, s_bar, thin_share=0.5):
    branches = decompose(root, kids)
    med = [float(np.median(radius[nodes])) for nodes, _, _ in branches]
    out = []
    for nodes, parent, junction in branches:
        if parent < 0:
            continue
        reach = radius[junction] * s_bar
        k = 0
        while k < len(nodes) and phi[nodes[k]] - phi[junction] < reach:
            k += 1
        if k == 0 or k == len(nodes):
            continue
        if np.median(radius[nodes[k:]]) < thin_share * med[parent]:
            out.append((junction, nodes[:k], nodes[k]))
    return out


# Each timed piece's tree, pruned.
def grow_trees(z, roots, graph, rr, cc, piece, m_raw, t_first, radius,
               junction_of, stretch_of, s_row, s_col, s_bar, min_spur, hung_loop_mm=2.0):
    node_branch = np.full(len(rr), -1)
    node_phi = np.full(len(rr), np.nan)
    br = {k: [] for k in ("parent", "piece", "junction_s", "ref")}
    timed = np.zeros(len(z["root"]), bool)
    kept, junctions, cuts = [], [], []
    for p, (near, root) in roots.items():
        region = piece == p
        fill = node_times(near, region & m_raw, t_first, len(rr))
        children, phi, hung = piece_stretch_tree(
            graph, rr, cc, piece, p, root, s_row, s_col, junction_of,
            stretch_of, fill)
        loops = [h for h in hung if h[3] > hung_loop_mm]
        kids = prune(root, children, phi, radius, s_bar, min_spur, keep=[h[0] for h in loops])
        timed[p - 1] = True
        cuts += thin_starts(root, kids, phi, radius, s_bar)
        add_branches(br, decompose(root, kids), phi, p, node_branch, node_phi)
        kept += sorted(kids)
        junctions += [n for n in kids if len(kids[n]) >= 2]

    return dict(br=br, kept=kept, junctions=junctions, cuts=cuts, timed=timed,
                node_branch=node_branch, node_phi=node_phi)


# Each artery pixel's tree point: with junction disks, nearest, and with thin children given back.
def assign_pixels(px, inside, points, kept, m_closed, timed_px, piece, rr, cc,
                  radius, index, junctions, cuts, node_branch):
    shape = px.shape
    # each artery pixel at the nearest kept point along the vessel
    _, src = nearest_sources(inside, points)
    pix_node = np.where(px, src, -1)
    fallback = px & (pix_node < 0)
    if fallback.any():
        _, src2 = nearest_sources(m_closed & timed_px, points)
        pix_node[fallback] = src2[fallback]
        left = fallback & (pix_node < 0)
        if left.any():
            fr, fc = np.nonzero(left)
            d = np.hypot(fr[:, None] - points[None, :, 0],
                         fc[:, None] - points[None, :, 1])
            same = (piece[fr, fc][:, None]
                    == piece[points[:, 0], points[:, 1]][None])
            pix_node[fr, fc] = np.where(same, d, np.inf).argmin(1)
    pix_node_nearest = pix_node.copy()      # before the junctions' disks
    # within a junction's disk: the junction point, on the parent branch
    junction_px = np.zeros(shape, bool)
    if junctions:
        jpts = np.column_stack([rr[junctions], cc[junctions]]).astype(int)
        jr = radius[junctions]
        g, jsrc = nearest_sources(inside, jpts, limit=float(jr.max()) + 1e-9)
        hit = px & (jsrc >= 0)
        hit[hit] = g[hit] <= jr[jsrc[hit]]
        pix_node[hit] = index[np.asarray(junctions)[jsrc[hit]]]
        junction_px = hit
    # thin children: the parent keeps its pixels
    moved = np.zeros(shape, bool)
    if cuts:
        thin_b = np.unique(node_branch[[nxt for _, _, nxt in cuts]])
        on_thin = np.flatnonzero(np.isin(node_branch[kept], thin_b))
        allowed = np.setdiff1d(np.arange(len(kept)), on_thin)
        d3, src3 = nearest_sources(inside, points[allowed])
        reach = np.where(src3 >= 0, radius[kept][allowed][np.maximum(
            src3, 0)] + 1.0, -np.inf)
        moved = (px & np.isin(pix_node_nearest, on_thin) & (src3 >= 0)
                 & (d3 <= reach))
    pix_node_parent = pix_node_nearest.copy()
    if moved.any():
        pix_node_parent[moved] = allowed[src3[moved]]

    return pix_node, pix_node_nearest, pix_node_parent, junction_px


# The arterial tree of one run's artery maps.
def build_artery_tree(z, spacing=None, spur_min_mm=3.0, spur_min_px=5.0):
    out = {"skipped": str(z.get("skipped", "")) or "", "no_spacing": spacing is None}
    if out["skipped"]:
        return out
    shape = z["m_raw"].shape
    s_row, s_col = (1.0, 1.0) if spacing is None else map(float, spacing)
    s_bar = float(np.sqrt(s_row * s_col))
    min_spur = spur_min_px if spacing is None else spur_min_mm
    skel = z["skeleton"].astype(bool)
    piece = z["piece"]
    m_raw = np.asarray(z["m_raw"], bool) & ~np.asarray(z["static"], bool)    # less the static pixels
    m_closed = z["m_closed"].astype(bool)
    t_first = np.asarray(z["t_tree"], float)            # each pixel's tree fill time (s)
    rr, cc = np.nonzero(skel)
    edt = distance_transform_edt(m_closed)
    radius = np.maximum(edt[rr, cc] - 0.5, 0.0)
    # the routes by length over radius: around a tight bend, not across a
    # thin bridge where its walls touch
    route = route_radius(z)
    node, flow_graph = artery_maps.skeleton_graph(
        skel, resistance=route if route is not None else edt)
    # each timed piece's root point, a junction of its own
    roots = {}
    for p in range(1, int(piece.max()) + 1):
        r0, c0 = (int(x) for x in z["root"][p - 1])
        if r0 < 0 or bool(z["no_timing"][p - 1]):
            continue
        region = piece == p
        near = artery_maps.nearest_node(region, skel & region, node)
        roots[p] = (near, int(near[r0, c0]))
    forced = np.zeros(skel.shape, bool)
    for _, r in roots.values():
        forced[rr[r], cc[r]] = True
    jl, el = artery_maps.skeleton_parts(skel, forced)
    junction_of, stretch_of = jl[rr, cc], el[rr, cc]

    g = grow_trees(z, roots, flow_graph, rr, cc, piece, m_raw, t_first,
                   radius, junction_of, stretch_of, s_row, s_col,
                   s_bar, min_spur)
    br, kept, junctions, cuts = g["br"], g["kept"], g["junctions"], g["cuts"]
    timed, node_branch, node_phi = g["timed"], g["node_branch"], g["node_phi"]

    kept = np.asarray(kept, int)
    ref = np.asarray(br["ref"], float)
    index = np.full(len(rr), -1)
    index[kept] = np.arange(len(kept))
    timed_px = np.isin(piece, np.flatnonzero(timed) + 1)
    px = m_raw & timed_px
    points = np.column_stack([rr[kept], cc[kept]]).astype(int)

    inside = (m_raw | skel) & timed_px
    pix_node, pix_node_nearest, pix_node_parent, junction_px = assign_pixels(
        px, inside, points, kept, m_closed, timed_px, piece, rr, cc, radius, index, junctions, cuts,
        node_branch)

    pts_branch = node_branch[kept]
    pts_phi = node_phi[kept]
    pts_s = pts_phi - ref[pts_branch]
    pts_piece = (np.asarray(br["piece"], int)[pts_branch] if len(kept)
                 else np.zeros(0, int))
    on = pix_node >= 0
    pix_phi = np.full(shape, np.nan)
    pix_piece = np.zeros(shape, int)
    pix_phi[on] = pts_phi[pix_node[on]]
    pix_piece[on] = pts_piece[pix_node[on]]
    out.update(
        pix_phi_mm=pix_phi, pix_piece=pix_piece, junction_px=junction_px,
        pix_node_nearest=pix_node_nearest, pix_node_parent=pix_node_parent,
        node_branch=pts_branch, node_s_mm=pts_s, node_phi_mm=pts_phi, node_piece=pts_piece,
        parent=np.asarray(br["parent"], int).reshape(-1),
        junction_s=np.asarray(br["junction_s"], float).reshape(-1),
        timed=timed, root=np.asarray(z["root"], int).reshape(-1, 2))
    return out


# ------------------------------ one sequence ------------------------------


# The maps as arrays.
def maps_arrays(res, used, n):
    arrays = {
        "used": np.asarray(used, int),
        "arterial_frames": np.asarray(res["arterial_frames"], int),
        "arrival": -1 if res["arrival"] is None else res["arrival"],
        "blush_frame": -1 if res["blush_frame"] is None
        else res["blush_frame"],
        "skipped": res["skipped"] or "", "n_frames": n}
    arrays.update(artery_maps.maps_to_arrays(res))
    return {k: np.asarray(v) for k, v in arrays.items()}


# The first fit frame at or after the blush frame, or -1.
def blush_fit_frame(maps, fit):
    k = int(maps["blush_frame"])
    later = [int(t) for t in fit if k >= 0 and t >= k]
    return min(later) if later else -1


# The run's grid side over the reference side (pixel-counted settings are scaled by it).
def grid_scale(dcfg, reference=256):
    size = dcfg.get("size")
    return 1.0 if not size else float(size[0]) / reference


# (maps, tree) of `seq`'s fit frames, every value an array.
def build_tree(cfg, seq, masks, mask_threshold=0.25):
    dcfg = cfg["data"]
    s, view = seq.subject, seq.view
    settings = artery_maps.settings(scale=grid_scale(dcfg))
    n = seq.n_frames
    fit = np.asarray(seq.fit_idx, int)
    every = len(fit) == n
    used = fit
    frames = seq.frames[:, 0].numpy()
    fov = seq.fov[0].numpy()
    shape = seq.frames.shape[-2:]
    native = np.zeros(masks.shape, bool)                # the vessel masks of the used frames
    native[..., used] = masks[..., used]
    grid = np.zeros((n,) + tuple(shape), bool)
    grid[used] = artery_maps.masks_to_grid(native[..., used], shape, mask_threshold)
    sp = native_spacing(dcfg["frame_times"], s, view)
    spacing = grid_spacing(sp, native.shape[:2], shape)
    text = artery_maps.text_mask(dcfg, seq.raw, used, shape)
    res = artery_maps.build_maps(
        frames, fov, grid, seq.clock, None if every else used, settings,
        lambda arterial: artery_maps.native_radius(native, arterial, shape, sp),
        spacing, text=text)
    maps = maps_arrays(res, used, n)
    tree = build_artery_tree(maps, spacing)
    tree.update(used=fit, blush_fit_frame=blush_fit_frame(maps, fit))
    tree = {k: np.asarray(v) for k, v in tree.items()}
    print(f"  tree ({seq.split_tag or 'every frame'}): arrival frame {int(maps['arrival'])}, "
          f"{len(tree.get('parent', []))} branches"
          + (f" (maps skipped: {maps['skipped']})" if str(maps["skipped"]) else ""))
    return maps, tree


# What the labels need from the all-frame maps and tree; None when the maps skipped the run.
def label_inputs(cfg, seq, maps, tree):
    if str(maps["skipped"]):
        return None
    labels = {k: maps[k] for k in LABEL_KEYS if k in maps}
    if "pix_node_nearest" in tree:
        labels["tree_pix_node_nearest"] = tree["pix_node_nearest"]
    ref_tree = {k: tree[k] for k in TREE_KEYS}
    raw = seq.raw
    text = artery_maps.text_mask(cfg["data"], raw, np.arange(raw.shape[-1]),
                                 tuple(seq.frames.shape[-2:]))
    return {"labels": labels, "tree": ref_tree, "nearest": tree.get("pix_node_nearest"), "text": text}
