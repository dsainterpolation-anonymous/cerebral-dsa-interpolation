"""The contrast transport model C_x(t): the contrast profile A(t), the arterial component along the
arterial tree, and the capillary-venous component (box-residue model) of every pixel.
"""

import functools
import math
import threading
import warnings
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FRAME_ANCHOR_MIN_MM = 20.0  # timing anchors at least this far apart along a path
LN2 = math.log(2.0)     # a front's half-peak comes ln 2 theta after it
SQRT2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
COMPILE_ON = ("cuda",)  # devices whose tensors `compiled` functions run through torch.compile


# ------------------------------- closed forms -------------------------------


# fn through torch.compile on COMPILE_ON devices while gradients are on, else as written.
def compiled(fn):
    state = {"run": None, "failed": False}

    # Compiled call when possible, eager otherwise or after a compile error.
    @functools.wraps(fn)
    def run(*args):
        if state["failed"] or not torch.is_grad_enabled() or not all(
                isinstance(a, torch.Tensor) and a.device.type in COMPILE_ON
                for a in args):
            return fn(*args)
        try:
            if state["run"] is None:
                state["run"] = torch.compile(fn, dynamic=True)
            return state["run"](*args)
        except Exception as exc:
            state["failed"] = True
            warnings.warn(f"{fn.__name__}: torch.compile failed "
                          f"({type(exc).__name__}: {exc}); eager from here")
            return fn(*args)

    run.eager = fn
    return run


# Standard normal density.
def normal_pdf(x):
    return torch.exp(-0.5 * x * x) * INV_SQRT_2PI


# Normal CDF of width w convolved with an exponential of mean theta, and its time derivative.
def emg(t, w, theta, r0=1e-3):
    s = t / w
    r = theta / w
    small = r < r0
    ps, cdf = normal_pdf(s), torch.special.ndtr(s)
    rs = torch.where(small, r, torch.zeros_like(r))
    e_series = cdf - ps * (rs + rs * rs * s + rs ** 3 * (s * s - 1))
    f_series = ps / w * (1 + rs * s + rs * rs * (s * s - 1)
                         + rs ** 3 * (s ** 3 - 3 * s))
    th = torch.where(small, w + torch.zeros_like(theta), theta)
    u = w / th
    lo = s <= u
    zero = torch.zeros_like(s)
    x = torch.where(~small & lo, (u - s) / SQRT2, zero)
    below = 0.5 * torch.exp(-0.5 * s * s) * torch.special.erfcx(x)
    ex = torch.where(~small & ~lo, u * (0.5 * u - s), zero)
    above = torch.exp(ex) * torch.special.ndtr(
        torch.where(~small & ~lo, s - u, zero))
    tail = torch.where(lo, below, above)
    return (torch.where(small, e_series, cdf - tail),
            torch.where(small, f_series, tail / th))


# The contrast profile A(t) = Phi(t / w_r) - Phi((t - H) / w_f).
def profile_value(t, w_r, H, w_f):
    return torch.special.ndtr(t / w_r) - torch.special.ndtr((t - H) / w_f)


# G(x) = x Phi(x) + phi(x), computed without cancellation.
def ramp(x):
    xn = torch.where(x > 0, -x, x)
    g = xn * torch.special.ndtr(xn) + normal_pdf(xn)
    return torch.where(x > 0, x + g, g)


# Integral of the profile from -inf to t.
def profile_integral(t, w_r, H, w_f):
    return w_r * ramp(t / w_r) - w_f * ramp((t - H) / w_f)


# The contrast profile's integral and value at s.
def profile_terms(s, w_r, H, w_f):
    x_r, x_f = s / w_r, (s - H) / w_f
    n_r = torch.where(x_r > 0, -x_r, x_r)
    n_f = torch.where(x_f > 0, -x_f, x_f)
    c_r, c_f = torch.special.ndtr(n_r), torch.special.ndtr(n_f)
    g_r = n_r * c_r + normal_pdf(n_r)
    g_f = n_f * c_f + normal_pdf(n_f)
    integral = (w_r * torch.where(x_r > 0, x_r + g_r, g_r)
                - w_f * torch.where(x_f > 0, x_f + g_f, g_f))
    phi_r = torch.where(x_r > 0, 1 - c_r, c_r)
    phi_f = torch.where(x_f > 0, 1 - c_f, c_f)
    return integral, phi_r - phi_f


# Capillary-venous curves of pixels (CBF, d, MTT) at times t under the profile.
@compiled
def cv_curve(t, f, d, m, t0, w_r, H, w_f):
    u = t - d
    return f * (profile_integral(u - t0, w_r, H, w_f) / H
                    - profile_integral(u - m - t0, w_r, H, w_f) / H)


# Capillary-venous rates of pixels (CBF, d, MTT) at times t under the profile.
@compiled
def cv_rate(t, f, d, m, t0, w_r, H, w_f):
    u = t - d
    return f * (profile_value(u - t0, w_r, H, w_f) / H
                - profile_value(u - m - t0, w_r, H, w_f) / H)


# Every tree point's curve and its time derivative.
@compiled
def node_curves(t, tau, theta, w_r, H, w_f):
    x = t - tau + theta
    e1, f1 = emg(x, w_r, theta)
    e2, f2 = emg(x - H, w_f, theta)
    return e1 - e2, f1 - f2


# Logit of q, clipped away from 0 and 1.
def _logit(q):
    q = np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


# Inverse softplus.
def _inv_softplus(y):
    y = np.maximum(np.asarray(y, float), 1e-6)
    return np.where(y > 20, y, np.log(np.expm1(np.minimum(y, 20))))


# ---------------------------------- reuse -----------------------------------


# The tensors of a result: itself, or those in a tuple, list or dict.
def _leaves(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (tuple, list)):
        return [y for y in x if isinstance(y, torch.Tensor)]
    return []


# Identity and version of each tensor.
def _stamp(tensors):
    return tuple((x._version, x.data_ptr(), x.device, x.requires_grad)
                 for x in tensors)


_REUSING = threading.local()


# Within it, `Reuse` hands back results whose inputs have not changed.
@contextmanager
def reusing():
    _REUSING.depth = getattr(_REUSING, "depth", 0) + 1
    try:
        yield
    finally:
        _REUSING.depth -= 1


# Cache of results computed from unchanged tensors that need no gradient.
class Reuse:

    # Empty cache.
    def __init__(self):
        self.kept = {}

    # Copies and pickles start empty.
    def __getstate__(self):
        return {}

    # Copies and pickles start empty.
    def __setstate__(self, state):
        self.kept = {}

    # compute(), or inside `reusing` its earlier result from the same tensors and settings.
    def get(self, name, tensors, settings, compute):
        if not getattr(_REUSING, "depth", 0):
            return compute()
        if any(x.requires_grad for x in tensors):
            self.kept.pop(name, None)
            return compute()
        stamp = _stamp(tensors)
        hit = self.kept.get(name)
        if hit is not None:
            src, was, held, out, out_was = hit
            if (len(src) == len(tensors)
                    and all(a is b for a, b in zip(src, tensors))
                    and was == stamp and held == settings
                    and _stamp(_leaves(out)) == out_was):
                return out
        out = compute()
        if any(x.requires_grad for x in _leaves(out)):
            self.kept.pop(name, None)
        else:
            self.kept[name] = (list(tensors), stamp, settings, out,
                               _stamp(_leaves(out)))
        return out


# ----------------------------- contrast profile -----------------------------


# ContrastProfile keyword bounds from the physics settings.
def profile_settings(p):
    return {"w_f_min": float(p["fall_width_min_s"]), "plateau_factor": float(p["min_plateau_ratio"])}


# Contrast profile of S starts: the fixed rise width w_r, and H and w_f within their bounds.
class ContrastProfile(nn.Module):

    # The fixed w_r, and raw parameters of H and w_f from starting values.
    def __init__(self, w_r, H, w_f, span, w_f_min=0.02, plateau_factor=2.0):
        super().__init__()
        self.reuse = Reuse()
        self.span = float(span)
        self.w_f_min = float(w_f_min)
        self.plateau_factor = float(plateau_factor)
        w_r, H, w_f = (np.atleast_1d(np.asarray(x, float)) for x in
                       (w_r, H, w_f))
        w_f = np.clip(w_f, self.w_f_min, self.span)
        self.register_buffer("w_r", torch.as_tensor(w_r, dtype=torch.float32))
        self.w_f_raw = nn.Parameter(torch.as_tensor(
            _logit((w_f - self.w_f_min) / (self.span - self.w_f_min)),
            dtype=torch.float32))
        lo = self.plateau_factor * np.maximum(w_r, w_f)
        self.h_raw = nn.Parameter(torch.as_tensor(
            _inv_softplus(np.minimum(H, self.span) - lo),
            dtype=torch.float32))

    # {w_r, H, w_f}, each (S,), reused while unchanged.
    def forward(self):
        return dict(self.reuse.get(
            "values", list(self._parameters.values()),
            (self.span, self.w_f_min, self.plateau_factor), self.values))

    # {w_r, H, w_f}: w_r as fixed, H and w_f from their raw parameters.
    def values(self):
        w_r = self.w_r
        w_f = self.w_f_min + (self.span - self.w_f_min) * torch.sigmoid(
            self.w_f_raw)
        H = self.plateau_factor * torch.maximum(w_r, w_f) + F.softplus(
            self.h_raw)
        H = torch.clamp(H, max=self.span)
        return {"w_r": w_r, "H": H, "w_f": w_f}


# A_in: the contrast profile from the root arrival time T_root (t0), normalised to unit area.
class InputProfile(nn.Module):

    # T_root (t0, not learned) and the contrast profile (given or built).
    def __init__(self, t0, w_r=None, H=None, w_f=None, horizon=1.0, profile=None, bounds=None):
        super().__init__()
        self.t0 = nn.Parameter(torch.as_tensor(t0, dtype=torch.float32).clone())
        self.t0.requires_grad_(False)
        self.profile = (profile if profile is not None
                        else ContrastProfile(w_r, H, w_f, horizon,
                                          **(bounds or {})))

    # w_r, H and w_f as tensors.
    def params(self):
        return {k: v[0] for k, v in self.profile().items()}

    # A_in at s seconds after T_root.
    def density(self, s):
        p = self.params()
        return profile_value(s, p["w_r"], p["H"], p["w_f"]) / p["H"]

    # The integral of A_in at s seconds after T_root.
    def cumulative(self, s):
        p = self.params()
        return profile_integral(s, p["w_r"], p["H"], p["w_f"]) / p["H"]

    # Time from T_root to the middle of the plateau.
    @property
    def peak_time(self):
        return 0.5 * self.params()["H"]

    # a(u) for a view, u on the clock (s).
    def value(self, u, view):
        return self.density(u - self.t0[view])

    # A(u) for a view, u on the clock (s).
    def integral(self, u, view):
        return self.cumulative(u - self.t0[view])


# ---------------------------- arterial component ----------------------------


# Each tree point's fill frame: median over its pixels of the first frame at half peak.
def point_fill(tree, y, base):
    node = np.asarray(tree["pix_node_nearest"]).reshape(-1)
    P = len(np.asarray(tree["node_branch"]).reshape(-1))
    c = y.reshape(len(y), -1) - np.asarray(base, float).reshape(1, -1)
    on = node >= 0
    c = c[:, on]
    peak = c.max(0)
    ok = peak > 0
    first = np.full(c.shape[1], -1)
    reached = c[:, ok] >= 0.5 * peak[ok][None]
    first[ok] = np.where(reached.any(0), reached.argmax(0), -1)
    nd = node[on]
    keep = first >= 0
    out = np.full(P, -1)
    if not keep.any():
        return out
    order = np.argsort(nd[keep], kind="stable")
    nds, fs = nd[keep][order], first[keep][order]
    cut = np.flatnonzero(np.diff(nds)) + 1
    for group, f in zip(np.split(nds, cut), np.split(fs, cut)):
        out[group[0]] = int(np.median(f))
    return out


# The tree's points as chains along the flow, following the longest subtree at each fork.
def tree_chains(up, step, order):
    P = len(up)
    below = np.asarray(step, float).copy()
    for q in order[::-1]:
        if up[q] >= 0:
            below[up[q]] += below[q]
    kids = [[] for _ in range(P)]
    for q in order:
        if up[q] >= 0:
            kids[up[q]].append(int(q))
    queue = [int(q) for q in order if up[q] < 0]
    chains, i = [], 0
    while i < len(queue):
        chain = [queue[i]]
        i += 1
        while kids[chain[-1]]:
            k = kids[chain[-1]]
            heavy = max(k, key=lambda q: below[q])
            queue.extend(q for q in k if q != heavy)
            chain.append(heavy)
        chains.append(np.asarray(chain, int))
    return chains


# Non-decreasing least-absolute-error fit to integers (pool adjacent violators).
def isotonic_median(y):
    pools = []
    for v in y:
        pools.append([[int(v)], int(v)])
        while len(pools) > 1 and pools[-2][1] > pools[-1][1]:
            vals = sorted(pools[-2][0] + pools[-1][0])
            pools.pop()
            pools[-1] = [vals, vals[(len(vals) - 1) // 2]]
    return np.concatenate([[m] * len(v) for v, m in pools])


# The run's median front speed (mm/s) from the points timed inside the frames; nan without.
def front_speed(up, step, order, curve, times):
    up = np.asarray(up)
    step = np.asarray(step, float)
    curve = np.asarray(curve, float)
    times = np.asarray(times, float)
    dist = np.zeros(len(up))
    for i in order:
        dist[i] = (dist[up[i]] if up[i] >= 0 else 0.0) + step[i]
    m = np.isfinite(curve) & (curve > times[0]) & (curve < times[-1])
    if m.sum() < 2:
        return float("nan")
    d10, d90 = np.percentile(dist[m], [10, 90])
    t10, t90 = np.percentile(curve[m], [10, 90])
    return float((d90 - d10) / max(t90 - t10, 1e-3))


# Timing anchors of each chain where its fill frame steps up, and every point's front time.
def chain_layout(up, step, order, fill, times, v_max=None, earliest=-np.inf,
                 min_mm=20.0):
    step = np.asarray(step, float)
    fill = np.asarray(fill, float)
    floor = step / v_max if v_max else np.zeros_like(step)
    chains = tree_chains(up, step, order)
    curve = np.zeros(len(up))
    owner = np.full(len(up), -1)
    kc, kxs, khs, starts, speed = [], [], [], [], []
    for c, ch in enumerate(chains):
        owner[ch] = c
        p0 = ch[0]
        x = np.r_[0.0, np.cumsum(step[ch[1:]])]
        joined = None if up[p0] < 0 else curve[up[p0]] + floor[p0]
        k = fill[ch]
        has = k >= 0
        px, py = [], []
        if has.sum() >= 2:
            iso = isotonic_median(k[has])
            xs = x[has]
            kx, ky = [], []
            if iso[0] >= 1:
                kx.append(xs[0]); ky.append(times[iso[0] - 1])
            for m in np.flatnonzero(np.diff(iso) > 0):
                ka, kb = iso[m], iso[m + 1]
                xb = 0.5 * (xs[m] + xs[m + 1])
                if kb == ka + 1:
                    kx.append(xb); ky.append(times[ka])
                else:
                    kx += [xb - min_mm / 2, xb + min_mm / 2]
                    ky += [times[ka], times[kb - 1]]
            for xx, yy in zip(kx, ky):
                xx = max(xx, px[-1] + min_mm) if px else xx
                if xx < x[-1]:
                    px.append(float(xx)); py.append(float(yy))
            last = iso[-1]
            lo_t = times[last - 1] if last >= 1 else -np.inf
            if len(px) >= 2:
                s1 = (py[-1] - py[-2]) / max(px[-1] - px[-2], 1e-9)
                t_tip = py[-1] + s1 * (x[-1] - px[-1])
            else:
                t_tip = times[last]
            t_tip = float(np.clip(t_tip, lo_t, times[last]))
            if joined is not None:
                start = joined
            elif len(px) >= 2 and px[0] > 0:
                s0 = (py[1] - py[0]) / max(px[1] - px[0], 1e-9)
                start = max(py[0] - s0 * px[0], min(earliest, py[0]))
            else:
                start = py[0] if py else t_tip
            if px and px[0] <= 0:
                px, py = px[1:], py[1:]
            if x[-1] > (px[-1] if px else 0.0):
                px.append(float(x[-1])); py.append(t_tip)
        else:
            start = joined if joined is not None else 0.0
            v = speed[owner[up[p0]]] if up[p0] >= 0 else 0.0
            if x[-1] > 0:
                px, py = [float(x[-1])], [start + v * x[-1]]
        py = list(np.maximum.accumulate(np.r_[start, py])[1:]) if py else []
        nx, ny = np.r_[0.0, px], np.r_[start, py]
        curve[ch] = np.interp(x, nx, ny) if len(nx) > 1 else start
        speed.append((ny[-1] - ny[0]) / nx[-1] if nx[-1] > 0 else 0.0)
        starts.append(float(start))
        kc += [c] * len(px); kxs += px; khs += py
    return {"chain": np.asarray(kc, int), "x": np.asarray(kxs, float),
            "h": np.asarray(khs, float), "start": np.asarray(starts, float),
            "curve": curve}


# Upstream neighbour, step length and an upstream-first order of the tree's points.
def upstream_points(tree):
    nb = np.asarray(tree["node_branch"], int).reshape(-1)
    s = np.asarray(tree["node_s_mm"], float).reshape(-1)
    phi = np.asarray(tree["node_phi_mm"], float).reshape(-1)
    parent = np.asarray(tree["parent"], int).reshape(-1)
    js = np.asarray(tree["junction_s"], float).reshape(-1)
    P = len(nb)
    up = np.full(P, -1)
    step = np.zeros(P)
    junction = np.zeros(P, bool)
    of = {b: np.flatnonzero(nb == b)[np.argsort(s[nb == b])]
          for b in range(len(parent))}
    order = []
    for b in range(len(parent)):                # parents come first
        prev = None
        if parent[b] >= 0 and len(of[parent[b]]):
            pts = of[parent[b]]
            prev = int(pts[np.argmin(np.abs(s[pts] - js[b]))])
        for i in of[b]:
            if prev is None:
                step[i] = phi[i]
            else:
                up[i] = prev
                junction[i] = nb[prev] != b
                step[i] = s[i] if junction[i] else s[i] - s[prev]
            prev = i
            order.append(int(i))
    return up, np.maximum(step, 0.0), np.asarray(order, int)


# Each artery pixel's amplitude cap: k x its largest contrast over the fit frames.
def amplitude_cap(peak, k, amp_cap_floor=0.1):
    m = np.asarray(peak, float).reshape(-1)
    m = np.maximum(m, amp_cap_floor * np.median(np.maximum(m, 0.0)))
    return k * m


# Arrival times: a front between data-placed anchors, no stretch faster than the speed limits.
class FramesTiming:

    # Layout, speed limit and buffers of the artery's timing.
    def __init__(self, art, tree, pcfg):
        up, step, order = upstream_points(tree)
        self.frame_tree = (up, step, tree_chains(up, step, order))
        layout = pcfg["_frames"]
        self.layout = layout
        k = pcfg["max_speed_factor"]
        v = float(k) * float(layout["v_median"])
        art.register_buffer("frame_v_limit", torch.tensor(
            v if np.isfinite(v) and v > 0 else np.inf,
            dtype=torch.float32))
        self.set_layout(art)

    # The chain layout of the arterial-phase frames and its median front speed, into q["_frames"].
    @staticmethod
    def prepare(q, tree, y, base0, clock, v_max, earliest):
        up, step, order = upstream_points(tree)
        fill = point_fill(tree, y, base0)
        layout = chain_layout(up, step, order, fill, clock, v_max, earliest,
                              FRAME_ANCHOR_MIN_MM)
        layout["v_median"] = front_speed(up, step, order, layout["curve"],
                                         clock)
        q["_frames"] = layout

    # Travel: floors plus softplus(rho), summed along each point's stretches.
    def travel(self, art):
        return (art.frame_floor + F.softplus(art.rho)) @ art.frame_w.T

    # The arrival-time parameters fitted in stage 1.
    def timing_parameters(self, art):
        return [art.t_root, art.rho]


# Every leaf's path from its piece's first point.
def leaf_paths(up, order):
    up = np.asarray(up)
    kids = np.zeros(len(up), int)
    for i in order:
        if up[i] >= 0:
            kids[up[i]] += 1
    out = []
    for leaf in np.flatnonzero(kids == 0):
        path = [int(leaf)]
        while up[path[-1]] >= 0:
            path.append(int(up[path[-1]]))
        out.append(np.asarray(path[::-1]))
    return out


# Every leaf path laid out alone: its anchors' distances and half-peak times.
def path_layouts(tree, fill, clock, v_max, earliest, anchor_min_mm):
    up, step, order = upstream_points(tree)
    fill = np.asarray(fill)
    out = []
    for path in leaf_paths(up, order):
        n = len(path)
        L = chain_layout(np.r_[-1, np.arange(n - 1)], step[path],
                         np.arange(n), fill[path], clock, v_max, earliest,
                         anchor_min_mm)
        out.append({"path": path, "x": np.asarray(L["x"], float),
                    "h": np.asarray(L["h"], float)})
    return out


# Timing fitted on every root-to-leaf path at once, each step's time the mean over its paths.
class PathFitTiming(FramesTiming):

    # Upstream order, then the frames timing.
    def __init__(self, art, tree, pcfg):
        self._order = upstream_points(tree)
        super().__init__(art, tree, pcfg)

    # The chain layout, then every leaf path's own layout into q["_frames"]["paths"].
    @staticmethod
    def prepare(q, tree, y, base0, clock, v_max, earliest):
        FramesTiming.prepare(q, tree, y, base0, clock, v_max, earliest)
        lays = path_layouts(tree, point_fill(tree, y, base0), clock, v_max,
                            earliest, FRAME_ANCHOR_MIN_MM)
        q["_frames"]["paths"] = lays

    # Each path's stretches as columns, frame_w averaging them per step, and the floors.
    def set_layout(self, art):
        L = self.layout
        up, step, _ = self.frame_tree
        Pn = len(up)
        lays = L["paths"]
        n = sum(len(lay["x"]) for lay in lays)
        through = np.zeros(Pn)
        for lay in lays:
            through[lay["path"]] += 1
        D = np.zeros((Pn, n))
        length = np.zeros(n)
        col, cols = 0, []
        for lay in lays:
            path = lay["path"]
            x = np.r_[0.0, np.cumsum(step[path[1:]])]
            nx = np.r_[0.0, lay["x"]]
            seg = np.diff(nx)
            c = np.arange(col, col + len(lay["x"]))
            cols.append(c)
            col += len(lay["x"])
            length[c] = seg
            # the share of each stretch crossed by the time the path
            # reaches each of its points, step by step
            frac = np.clip((x[:, None] - nx[None, :-1])
                           / np.maximum(seg[None], 1e-9), 0.0, 1.0)
            dstep = np.diff(np.vstack([np.zeros((1, len(seg))), frac]),
                            axis=0)
            D[np.ix_(path, c)] += dstep / through[path][:, None]
        W = np.zeros((Pn, n))
        for i in self._order[2]:
            W[i] = (W[up[i]] if up[i] >= 0 else 0.0) + D[i]
        floor = length / art.v_max if art.v_max else np.zeros(n)
        limit = art.frame_v_limit
        if bool(torch.isfinite(limit)):
            floor = np.maximum(floor, length / float(limit))
        self.path_cols = cols
        set_buffers(art, (
            ("frame_w", torch.as_tensor(W, dtype=torch.float32), False),
            ("frame_floor", torch.as_tensor(floor, dtype=torch.float32),
             False),
            ("frame_len", torch.as_tensor(length, dtype=torch.float32),
             False)))

    # Roots at the layout's start times, each path's increments from its anchors; the paths' mean.
    def start(self, art, tree, pcfg, t_root, kappa):
        L = pcfg["_frames"]
        t_root = np.array(t_root, float)
        S = t_root.shape[0]
        up, step, chains = self.frame_tree
        piece = np.asarray(tree["node_piece"], int).reshape(-1) - 1
        for ch, h0 in zip(chains, L["start"]):
            if up[ch[0]] < 0:
                t_root[:, piece[ch[0]]] = h0
        floor = art.frame_floor.cpu().numpy().astype(float)
        k = np.median(np.atleast_2d(np.asarray(kappa, float)), axis=1)
        scale = 1 + k * LN2
        rho = np.zeros((S, len(floor)))
        for s in range(S):
            inc = np.zeros(len(floor))
            for lay, c in zip(L["paths"], self.path_cols):
                r0 = t_root[s, piece[lay["path"][0]]]
                T = 0.0
                for j, h in zip(c, lay["h"]):
                    inc[j] = max(floor[j] + 1e-6, (h - r0) / scale[s] - T)
                    T += inc[j]
            rho[s] = _inv_softplus(np.maximum(inc - floor, 1e-6))
        return t_root, rho


# Each step's segment between anchors (roots, junctions, tips, path anchors), with ends and lengths.
def segment_index(up, step, order, paths=()):
    up = np.asarray(up)
    kids = np.zeros(len(up), int)
    for i in order:
        if up[i] >= 0:
            kids[up[i]] += 1
    anchor = (up < 0) | (kids != 1)
    for lay in paths:
        path = np.asarray(lay["path"])
        x = np.r_[0.0, np.cumsum(step[path[1:]])]
        at = np.clip(np.searchsorted(x, np.asarray(lay["x"], float) - 1e-9),
                     0, len(path) - 1)
        anchor[path[at]] = True
    seg = np.full(len(up), -1)
    start, end, length = [], [], []
    for i in order:
        j = up[i]
        if j < 0 or anchor[j]:
            seg[i] = len(start)
            start.append(j)
            end.append(i)
            length.append(0.0)
        else:
            seg[i] = seg[j]
        end[seg[i]] = i
        length[seg[i]] += float(step[i])
    return (seg, np.asarray(start, int), np.asarray(end, int),
            np.asarray(length, float))


# Timing with one time per segment between anchors, started from the path fit it takes over.
class SegmentTiming(FramesTiming):

    # Upstream order, then the frames timing.
    def __init__(self, art, tree, pcfg):
        self._order = upstream_points(tree)
        super().__init__(art, tree, pcfg)

    # The segments from the layout's paths, frame_w, the floors and each segment's end anchors.
    def set_layout(self, art):
        up, step, _ = self.frame_tree
        order = self._order[2]
        seg = segment_index(up, step, order, self.layout["paths"])[0]
        n = int(seg.max()) + 1 if (seg >= 0).any() else 0
        length = np.zeros(n)
        np.add.at(length, seg[seg >= 0], step[seg >= 0])
        W = np.zeros((len(up), n))
        for i in order:
            if up[i] >= 0:
                W[i] = W[up[i]]
            if seg[i] >= 0:
                W[i, seg[i]] += step[i] / max(length[seg[i]], 1e-9)
        floor = length / art.v_max if art.v_max else np.zeros(n)
        limit = art.frame_v_limit
        if bool(torch.isfinite(limit)):
            floor = np.maximum(floor, length / float(limit))
        # each segment's upstream anchor (its first step's upstream point) and
        # downstream anchor (its last step's point)
        self.seg_start = np.zeros(n, int)
        self.seg_end = np.zeros(n, int)
        seen = np.zeros(n, bool)
        for i in order:
            s = seg[i]
            if s >= 0:
                if not seen[s]:
                    self.seg_start[s], seen[s] = up[i], True
                self.seg_end[s] = i
        set_buffers(art, (
            ("frame_seg", torch.as_tensor(seg, dtype=torch.long), True),
            ("frame_w", torch.as_tensor(W, dtype=torch.float32), False),
            ("frame_floor", torch.as_tensor(floor, dtype=torch.float32),
             False),
            ("frame_len", torch.as_tensor(length, dtype=torch.float32),
             False)))

    # Each segment's time from the path fit's travel across it, floors made up downstream.
    def start(self, art, tree, pcfg, t_root, kappa):
        hand = pcfg["_handover"]
        floor = art.frame_floor.cpu().numpy().astype(float)
        S = np.atleast_2d(t_root).shape[0]
        target = np.asarray(hand["travel"], float)
        T = np.zeros(len(target))
        inc = np.zeros(len(floor))
        for s in range(len(floor)):           # upstream segments first
            a, e = self.seg_start[s], self.seg_end[s]
            before = T[a] if a >= 0 else 0.0  # a root's own step: from 0
            inc[s] = max(floor[s] + 1e-6, target[e] - before)
            T[e] = before + inc[s]
        rho = np.tile(_inv_softplus(np.maximum(inc - floor, 1e-6)), (S, 1))
        return np.tile(np.asarray(hand["t_root"], float), (S, 1)), rho


# Register each (name, value, persistent) as a buffer of the artery.
def set_buffers(art, items):
    for name, value, keep in items:
        art.register_buffer(name, value, persistent=keep)


# The path fit during the first timing fit, else the segment timing.
def timing_class(pcfg):
    if pcfg.get("_frames_phase") == "paths":
        return PathFitTiming
    return SegmentTiming


# The arterial component C^art of one view's artery pixels, S starts at once.
class ArterialComponent(nn.Module):

    # Tree buffers, arrival times, capillary-venous start and amplitudes.
    def __init__(self, tree, v_max, pcfg, t_root, kappa, a):
        super().__init__()
        self.reuse = Reuse()
        self.v_max = None if v_max is None else float(v_max)
        self.setup_tree(tree, pcfg)
        self.setup_timing(tree, pcfg, t_root, kappa)
        self.setup_cv()
        self.setup_amplitudes(pcfg, a)

    # Which point each artery pixel reads, the pieces and the t_root brackets.
    def setup_tree(self, tree, pcfg):
        px = np.flatnonzero(tree["pix_node_parent"].reshape(-1) >= 0)
        flat = np.asarray(tree["pix_node_parent"]).reshape(-1)
        node_piece = np.asarray(tree["node_piece"], int).reshape(-1)
        self.register_buffer("idx", torch.as_tensor(px, dtype=torch.long))
        self.register_buffer("cv_idx", torch.as_tensor(
            np.flatnonzero(flat < 0), dtype=torch.long), persistent=False)
        self.register_buffer("pix_node", torch.as_tensor(flat[px],
                                                         dtype=torch.long))
        self.register_buffer("junction", torch.as_tensor(
            np.asarray(tree["junction_px"], bool).reshape(-1)[px]))
        self.register_buffer("node_branch", torch.as_tensor(
            np.asarray(tree["node_branch"], int).reshape(-1),
            dtype=torch.long))
        self.register_buffer("node_piece", torch.as_tensor(
            node_piece - 1, dtype=torch.long))
        timed = np.asarray(tree["timed"], bool).reshape(-1)
        self.register_buffer("timed", torch.as_tensor(timed))
        # each piece's t_root bracket; for fitting only, not saved
        for name in ("root_lo", "root_hi"):
            self.register_buffer(name, torch.as_tensor(
                np.asarray(pcfg[f"_{name}"], float),
                dtype=torch.float32), persistent=False)

    # The timing, its starting t_root and rho, and the fixed kappa.
    def setup_timing(self, tree, pcfg, t_root, kappa):
        self.timing_model = timing_class(pcfg)(self, tree, pcfg)
        t_root, rho = self.timing_model.start(self, tree, pcfg, t_root,
                                              kappa)
        self.t_root = nn.Parameter(
            torch.as_tensor(t_root, dtype=torch.float32))
        self.rho = nn.Parameter(torch.as_tensor(rho, dtype=torch.float32))
        self.register_buffer("kappa_value", torch.full(
            np.shape(kappa), float(pcfg["kappa"]), dtype=torch.float32))

    # The per-pixel earliest start of the capillary-venous curve every artery pixel carries.
    def setup_cv(self):
        # fixed once the artery's shape is fitted (`fix_cv_start`)
        self.register_buffer("cv_start_px", torch.full(
            (self.idx.numel(),), float("nan")))

    # The amplitudes a and their cap.
    def setup_amplitudes(self, pcfg, a):
        self.a_raw = nn.Parameter(torch.as_tensor(_inv_softplus(a),
                                                  dtype=torch.float32))
        self.register_buffer("a_cap", torch.as_tensor(amplitude_cap(
            pcfg["_amp_peak"], float(pcfg["amplitude_cap"])), dtype=torch.float32))

    # Fixed kappa of every start.
    def kappa(self):
        return self.kappa_value

    # Every piece's t_root back inside its bracket.
    def clamp_roots(self):
        with torch.no_grad():
            self.t_root.copy_(torch.maximum(torch.minimum(
                self.t_root, self.root_hi[None]), self.root_lo[None]))

    # Every point's travel time from its piece's root.
    def travel(self):
        return self.timing_model.travel(self)

    # Tensors and settings `timing` reads, as a `Reuse` key.
    def held(self):
        amps = self.amplitude_parameters()
        tensors = [x for x in self._parameters.values()
                   if x is not None and not any(x is q for q in amps)]
        tensors += [x for x in self._buffers.values() if x is not None]
        settings = []
        for k, v in sorted({**vars(self),
                            **vars(self.timing_model)}.items()):
            if isinstance(v, torch.Tensor):
                tensors.append(v)
            elif v is None or isinstance(v, (bool, int, float, str)):
                settings.append((k, v))
        return tensors, tuple(settings)

    # Every point's mean arrival tau and dispersion theta, reused while unchanged.
    def timing(self):
        tensors, settings = self.held()
        return self.reuse.get("timing", tensors, settings, self.timing_now)

    # `timing`, computed.
    def timing_now(self):
        travel = self.travel()
        start = self.t_root[:, self.node_piece]
        # theta from each piece's own root; the mean arrival is theta after the front
        theta = self.kappa() * travel
        front = start + travel
        return front + theta, theta

    # Every artery pixel's amplitude, smoothly capped at a_cap.
    def amplitude(self, amp_cap_sharpness=4.0):
        a = F.softplus(self.a_raw)
        # a smooth cap: ~a well below it, never above it, never flat
        return a / (1 + (a / self.a_cap) ** amp_cap_sharpness) ** (
            1 / amp_cap_sharpness)

    # Every point's curve (or rate) at `times` under `profile`, reused for tensor times.
    def nodes(self, times, profile, rate=False):
        if not isinstance(times, torch.Tensor):
            return self.nodes_now(times, profile, rate)
        tensors, settings = self.held()
        tensors += [times] + [profile[k] for k in sorted(profile)]
        return self.reuse.get(("nodes", rate), tensors, settings,
                              lambda: self.nodes_now(times, profile, rate))

    # `nodes`, computed in float64 and returned as float32.
    def nodes_now(self, times, profile, rate=False):
        dt = torch.float64
        tau, theta = (x.to(dt)[:, None, :] for x in self.timing())
        t = torch.as_tensor(times).to(device=tau.device, dtype=dt)
        t = t.reshape(1, -1, 1)
        p = {k: v.to(dt).reshape(-1, 1, 1) for k, v in profile.items()}
        c, dc = node_curves(t, tau, theta, p["w_r"], p["H"], p["w_f"])
        return (dc if rate else c).float()

    # Per-point values at every artery pixel.
    def at_pixels(self, values):
        return values[..., self.pix_node.to(values.device)]

    # a c_p at every artery pixel.
    def curve(self, times, profile):
        c = self.at_pixels(self.nodes(times, profile))
        return self.amplitude()[:, None] * c

    # a dc_p/dt at every artery pixel.
    def rate(self, times, profile):
        return (self.amplitude()[:, None]
                * self.at_pixels(self.nodes(times, profile, rate=True)))

    # The arrival-time parameters fitted in stage 1.
    def timing_parameters(self):
        return self.timing_model.timing_parameters(self)

    # Earliest capillary-venous start of each artery pixel: fixed, else its point's tau plus H.
    def cv_start(self, profile):
        fixed = getattr(self, "cv_start_px", None)
        if fixed is not None and self.reuse.get(
                "cv_fixed", [fixed], (),
                lambda: bool(torch.isfinite(fixed).all())):
            return fixed
        with torch.no_grad():
            tau = self.timing()[0][0]
            start = self.at_pixels(tau)
            start = start + profile["H"][0].detach()
        return start.detach()

    # Fix every pixel's earliest capillary-venous start under `profile`.
    def fix_cv_start(self, profile):
        self.cv_start_px = torch.full_like(self.cv_start_px,
                                               float("nan"))
        start = self.cv_start(profile)
        with torch.no_grad():
            self.cv_start_px.copy_(start)

    # The amplitude parameters.
    def amplitude_parameters(self):
        return [self.a_raw]


# ------------------------ capillary-venous component ------------------------


# The residue parameters CBF_x, d_x and MTT_x, within bounds through sigmoids.
class ResidueParameters(nn.Module):

    # Raw parameters from starting values.
    def __init__(self, cbf, delay, mtt, max_cbf, max_delay, min_mtt, max_mtt):
        super().__init__()
        self.max_cbf, self.max_delay = float(max_cbf), float(max_delay)
        self.min_mtt, self.max_mtt = float(min_mtt), float(max_mtt)

        # A parameter at the logit of x's place in (lo, hi).
        def raw(x, lo, hi):
            return nn.Parameter(torch.logit(
                ((x - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)).float())

        self.cbf_raw = raw(cbf, 0.0, self.max_cbf)
        self.delay_raw = raw(delay, 0.0, self.max_delay)
        self.mtt_raw = raw(mtt, self.min_mtt, self.max_mtt)

    # (CBF, delay, MTT), each (V, H, W); delay and MTT in s.
    def forward(self):
        return (torch.sigmoid(self.cbf_raw) * self.max_cbf,
                torch.sigmoid(self.delay_raw) * self.max_delay,
                self.min_mtt + torch.sigmoid(self.mtt_raw)
                * (self.max_mtt - self.min_mtt))


# ------------------------- contrast transport model -------------------------


# The contrast transport model C_x = C^art_x + C^cv_x of one sequence (`arterial` once attached).
class ContrastTransportModel(nn.Module):

    # A_in and the residue parameters; no arterial component until attached.
    def __init__(self, a_in, residue):
        super().__init__()
        self.a_in, self.residue = a_in, residue
        self.arterial = None

    # (CBF, delay, MTT), each (V, H, W).
    def effective(self):
        return self.residue()

    # (n, V, H, W) the model's rate dC/dt at clock times tau.
    def rate(self, tau):
        cbf, delay, mtt = self.effective()
        prof = self.a_in.profile()
        vals = self.arterial.rate(tau, prof)[0] + self.artery_cv_part(tau, prof, rate=True)
        return self.on_arteries(self.cv_part(tau, cbf, delay, mtt, rate=True), vals)

    # (n, V, H, W) the model's curve C_kin at clock times tau.
    def curve(self, tau):
        cbf, delay, mtt = self.effective()
        prof = self.a_in.profile()
        vals = self.arterial.curve(tau, prof)[0] + self.artery_cv_part(tau, prof)
        return self.on_arteries(self.cv_part(tau, cbf, delay, mtt), vals)

    # (n, 1, H, W) the capillary-venous curve (or its rate), zero on the artery pixels.
    def cv_part(self, tau, cbf, delay, mtt, rate=False):
        idx = self.arterial.cv_idx
        f, d, m = (x[0].reshape(-1)[idx] for x in (cbf, delay, mtt))
        p = self.a_in.params()
        rest = (self.a_in.t0[0], p["w_r"], p["H"], p["w_f"])
        t = tau[:, None]
        n = tau.shape[0]
        vals = cv_rate(t, f, d, m, *rest) if rate else cv_curve(t, f, d, m, *rest)
        flat = vals.new_zeros((n, cbf[0].numel())).scatter(
            1, idx[None].expand(n, -1), vals)
        return flat.reshape(n, 1, *cbf.shape[-2:])

    # (N,) each artery pixel's capillary-venous delay from T_root: its earliest start plus d_x.
    def artery_cv_delay(self, profile=None):
        prof = self.a_in.profile() if profile is None else profile
        delay = self.effective()[1][0].reshape(-1)[self.arterial.idx]
        return (self.arterial.cv_start(prof) - self.a_in.t0[0]) + delay

    # (n, N) the capillary-venous curve (or rate) each artery pixel carries on top of its arterial one.
    def artery_cv_part(self, tau, profile=None, rate=False):
        cbf, _, _ = self.effective()
        f = cbf[0].reshape(-1)[self.arterial.idx][None]
        m = self.effective()[2][0].reshape(-1)[self.arterial.idx][None]   # MTT on the arteries
        u = tau[:, None] - self.artery_cv_delay(profile)[None]
        g = self.a_in.value if rate else self.a_in.integral
        return f * (g(u, 0) - g(u - m, 0))

    # x (n, V, H, W) with the artery pixels set to vals (n, N).
    def on_arteries(self, x, vals):
        n = x.shape[0]
        flat = x.reshape(n, -1).scatter(
            1, self.arterial.idx[None].expand(n, -1), vals.to(x.dtype))
        return flat.reshape(x.shape)


# Stop the contrast profile learning.
def freeze_profile(transport):
    for p in transport.a_in.parameters():
        p.requires_grad_(False)


# The model's parameters that still learn.
def trainable(transport):
    return [p for p in transport.parameters() if p.requires_grad]
