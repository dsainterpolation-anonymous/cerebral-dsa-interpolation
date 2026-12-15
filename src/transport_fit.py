"""Fitting the contrast transport model to a sequence's fit frames: initialisation from the contrast
fronts, then the arrival times, the contrast profile and the residue parameters in turn.
"""

import copy
import math

import numpy as np
import torch
from scipy.integrate import trapezoid
from scipy.special import ndtr

from . import arterial_tree, phases
from .transport import (ArterialComponent, ContrastProfile, ContrastTransportModel, InputProfile,
                        ResidueParameters, _inv_softplus,
                        freeze_profile, profile_settings, profile_terms, timing_class)

FUSED_ON = ("cuda",)    # devices whose parameters Adam updates fused


# ------------------------------ initialisation ------------------------------


# The contrast onset: the fit frame before arrival frame `first` (one interval before frame 0 at it).
def onset_time(first, clock, use=None):
    clock = np.asarray(clock, float)
    frames = (np.arange(len(clock)) if use is None
              else np.asarray(use, int))
    k = int(np.flatnonzero(frames == first)[0])
    if k == 0:
        return float(clock[frames[0]] - (clock[frames[1]] - clock[frames[0]]))
    return float(clock[frames[k - 1]])


# The onset and no-contrast level from the fit frames, given the arrival frame.
def onset_of(seq, first):
    fit = np.asarray(seq.fit_idx, int)
    level = phases.no_contrast_level(seq.frames.numpy()[fit, 0], seq.fov[0].numpy())
    return {"time": onset_time(first, seq.clock, fit), "level": level}


# The arrival frame, refused when there is none.
def need_arrival(seq, arrival):
    if arrival is None:
        raise ValueError(
            f"{seq.subject} {seq.split_tag}: no contrast arrival found in its tree file")
    return arrival


# E[max of n independent standard normals] (0 for n = 1).
def expected_max(n):
    x = np.linspace(-12.0, 12.0, 48001)
    pdf = np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return float(trapezoid(x * n * pdf * ndtr(x) ** (n - 1), x))


# Starting CBF, delay and MTT per pixel from the fit frames (baseline 0).
def initial_residues(seq, a_in, profile_start_s=-2.0):
    fit = [int(i) for i in seq.fit_idx]
    y = seq.frames[fit]                                   # (F, V, H, W)
    t = torch.tensor(seq.clock[fit], dtype=torch.float32)
    peak_val, peak_at = y.max(0)
    mtt = torch.full_like(y[0], 2.0)
    with torch.no_grad():
        s = torch.arange(profile_start_s, 3 * float(a_in.peak_time) + 4,
                         0.05)
        box = (a_in.cumulative(s) - a_in.cumulative(s - 2.0)).max()
        t0 = a_in.t0.detach().cpu()
        delay = (t[peak_at] - (t0.view(-1, 1, 1)
                               + a_in.peak_time.detach().cpu())).clamp(min=0)
    cbf = peak_val.clamp(min=0) / box.clamp(min=1e-3)
    return cbf, delay, mtt


# A transport model without its arterial component: A_in from T_root (`origin`), starting residues.
def transport_model(seq, pcfg, origin, w_r=None, H=None, w_f=None, profile=None):
    span = seq.duration
    if profile is not None:
        profile = copy.deepcopy(profile).cpu()
    a_in = InputProfile([origin], w_r, H, w_f, horizon=span,
                     profile=profile,
                     bounds=profile_settings(pcfg))
    cbf, delay, mtt = initial_residues(seq, a_in)
    return ContrastTransportModel(a_in, ResidueParameters(
        cbf, delay, mtt, pcfg["max_cbf"], span, pcfg["min_mtt"], span))


# When the curve first reaches `level` (interpolated), and whether it was already there.
def first_reaching(c, clock, level=0.5):
    hit = np.flatnonzero(c >= level)
    if not len(hit):
        return np.nan, False
    k = int(hit[0])
    if k == 0:
        return float(clock[0] - (clock[1] - clock[0])), True
    f = (level - c[k - 1]) / (c[k] - c[k - 1])
    return float(clock[k - 1] + f * (clock[k] - clock[k - 1])), False


# How long the normalised curve stays at or above half.
def time_above_half(c, clock):
    up, censored = first_reaching(c, clock)
    if censored:
        up = float(clock[0])
    if not np.isfinite(up):
        return np.nan
    k = int(np.argmax(c))
    after = np.flatnonzero(c[k:] < 0.5)
    if not len(after):
        return float(clock[-1] - up)
    j = k + int(after[0])
    f = (c[j - 1] - 0.5) / (c[j - 1] - c[j])
    return float(clock[j - 1] + f * (clock[j] - clock[j - 1]) - up)


# A percentile over the region's pixels of each pixel's curve over its own peak.
def root_curve(y, base, sel, q=50):
    if not sel.any():
        return None
    c = y[:, sel] - base[sel][None]
    peak = c.max(0)
    ok = peak > 0
    if not ok.any():
        return None
    return np.percentile(c[:, ok] / peak[ok][None], q, axis=1)


# Each timed piece's root region: its pixels near the root.
def root_regions(tree):
    near = arterial_tree.ROOT_PX if bool(tree["no_spacing"]) else arterial_tree.ROOT_MM
    ph = tree["pix_phi_mm"]
    out = {}
    for p in np.flatnonzero(np.asarray(tree["timed"], bool)) + 1:
        sel = tree["pix_piece"] == p
        if not sel.any():
            continue
        root = sel & (ph <= near)
        out[int(p)] = root if root.any() else sel & (ph <= np.nanmin(ph[sel]))
    return out


# Each piece's starting t_root: its root region's half-rise, else the onset.
def starting_timing(tree, y, base, clock, onset):
    t_root = np.full(len(tree["root"]), float(onset))
    for p, sel in root_regions(tree).items():
        c = root_curve(y, base, sel)
        t, _ = (np.nan, False) if c is None else first_reaching(c, clock)
        if np.isfinite(t):
            t_root[p - 1] = t
    return t_root


# H's start: the largest piece's root-curve time above half, else H_DEFAULT.
def starting_plateau(tree, y, base, clock, span, h_min=0.2, h_default=1.0):
    if tree is not None:
        regions = root_regions(tree)
        if regions:
            sizes = {p: int((tree["pix_piece"] == p).sum()) for p in regions}
            p = max(sizes, key=sizes.get)
            c = root_curve(y, base, regions[p])
            if c is not None:
                d = time_above_half(c, clock)
                if np.isfinite(d) and d >= h_min:
                    return float(min(d, span))
    return float(min(h_default, span))


# Fit-frame positions of the arterial phase: up to the first fit frame of the blush (all if too few).
def arterial_phase_frames(tree, fit, min_frames=3):
    fit = np.asarray(fit, int)
    last = int(tree["blush_fit_frame"])
    use = np.arange(len(fit)) if last < 0 else np.flatnonzero(fit <= last)
    if len(use) < min_frames:
        return np.arange(len(fit))
    return use


# Start the residue parameters of the artery pixels from what the fitted arterial component leaves.
def start_artery_cv(transport, data, artery_cbf0=1e-4, artery_delay0=0.1):
    f, a = transport.residue, transport.arterial
    idx = a.idx
    with torch.no_grad():
        _, _, mtt = f()
        cv_only = torch.ones(mtt[0].numel(), dtype=torch.bool,
                            device=mtt.device)
        cv_only[idx] = False
        m = float(mtt[0].reshape(-1)[cv_only].median()) if bool(
            cv_only.any()) else 0.5 * (f.min_mtt + f.max_mtt)
        prof = transport.a_in.profile()
        times = data.times(np.arange(len(data.clock)))
        left = data.y - a.curve(times, prof)[0]                 # (F, N)
        d = (a.cv_start(prof) - transport.a_in.t0[0] + artery_delay0)[None]
        u = times[:, None] - d
        g = transport.a_in.integral(u, 0) - transport.a_in.integral(u - m, 0)  # (F, N)
        cbf = ((left * g).sum(0) / (g * g).sum(0).clamp(min=1e-12)).clamp(
            min=artery_cbf0 * f.max_cbf, max=(1 - 1e-4) * f.max_cbf)

        # Write a value into the artery pixels of a sigmoid-bounded raw residue.
        def put(raw, value, lo, hi):
            q = ((torch.as_tensor(value, dtype=raw.dtype) - lo)
                 / (hi - lo)).clamp(1e-4, 1 - 1e-4)
            raw.view(raw.shape[0], -1)[:, idx] = torch.log(q / (1 - q))

        put(f.cbf_raw, cbf, 0.0, f.max_cbf)
        put(f.delay_raw, artery_delay0, 0.0, f.max_delay)
        put(f.mtt_raw, m, f.min_mtt, f.max_mtt)


# ------------------------------- optimisation -------------------------------


# Whether the loss fell by less than `tol` of itself over CONVERGED_STEPS (never with tol None).
def converged(history, tol, converged_steps=200):
    back = converged_steps // 100
    if tol is None or len(history) <= back:
        return False
    now, then = history[-1]["loss"], history[-1 - back]["loss"]
    return then - now < float(tol) * abs(now)


# Adam over `params`, fused when all are on a FUSED_ON device.
def adam_optimizer(params, lr):
    params = list(params)
    return torch.optim.Adam(params, lr=lr, fused=bool(params) and all(
        p.device.type in FUSED_ON for p in params))


# Minimise loss_fn() over `params` with Adam; the loss history ending with each start's loss.
def adam(loss_fn, params, steps, lr, after=None, tol=None):
    opt = adam_optimizer(params, lr)
    history = []
    for step in range(steps):
        losses = loss_fn()
        opt.zero_grad(set_to_none=True)
        losses.sum().backward()
        opt.step()
        if after is not None:
            after()
        if step % 100 == 0 or step + 1 == steps:
            history.append({"step": step + 1,
                            "loss": float(losses.detach().mean())})
            if step + 1 < steps and converged(history, tol):
                break
    with torch.no_grad():
        final = loss_fn().detach().cpu().numpy()
    if history:
        history[-1].update(loss=float(final.mean()),
                           losses=[float(x) for x in final])
    return history


# Set requires_grad on every parameter.
def requires(params, flag):
    for p in params:
        p.requires_grad_(flag)


# One run's artery-pixel data at the fit frames, its arterial-phase frames and the clock.
class ArteryData:

    # Artery pixels' values at the fit frames, on the device.
    def __init__(self, seq, tree, device):
        fit = np.asarray(seq.fit_idx, int)
        self.clock = np.asarray(seq.clock, float)[fit]
        flat = seq.frames[fit][:, 0].reshape(len(fit), -1)
        px = torch.as_tensor(np.flatnonzero(tree["pix_node_parent"].reshape(-1)
                                            >= 0), dtype=torch.long)
        self.y = flat[:, px].to(device)                  # (F, N)
        self.arterial = arterial_phase_frames(tree, fit)
        self.device = device
        self.made = {}

    # Clock times of fit frames `which`, float32 on the device, made once.
    def times(self, which):
        which = np.asarray(which)
        key = (which.dtype.str, which.shape, which.tobytes())
        if key not in self.made:
            self.made[key] = torch.as_tensor(self.clock[which],
                                             dtype=torch.float32,
                                             device=self.device)
        return self.made[key]

    # Each start's mean squared error on the artery pixels at fit frames `which`.
    def mse(self, artery, profile, which):
        pred = artery.curve(self.times(which), profile)
        return (pred - self.y[which][None]).pow(2).mean((1, 2))


# Stage 1: fit arrival times and amplitudes to the arterial-phase frames (MSE over its start).
def fit_arrival_stage(artery, data, prof, steps, lr, tol=None):
    with torch.no_grad():
        m0 = data.mse(artery, prof(), data.arterial).clamp(min=1e-12)
    timing = artery.timing_parameters()
    trained = timing + artery.amplitude_parameters()
    requires(list(artery.parameters()) + list(prof.parameters()), False)
    requires(trained, True)
    artery.clamp_roots()
    adam(lambda: data.mse(artery, prof(), data.arterial) / m0, trained, steps, lr,
         after=artery.clamp_roots, tol=tol)
    requires(timing, False)


# Stage 2: fit H, w_f and amplitudes to the arterial-phase or every fit frame, then freeze them.
def fit_profile_stage(artery, data, prof, steps, lr, arterial=True):
    frames = data.arterial if arterial else np.arange(len(data.clock))
    trained = [prof.h_raw, prof.w_f_raw] + artery.amplitude_parameters()
    requires(list(artery.parameters()) + list(prof.parameters()), False)
    requires(trained, True)
    h = adam(lambda: data.mse(artery, prof(), frames), trained, steps, lr)
    requires(trained, False)
    return h


# An arterial component of len(starts) starts at its starting values, with its (or the given) profile.
def build_artery(tree, pcfg, v_max, starts, y_art, clock_art, device,
                 prof=None, a0_floor=1e-3):
    S = len(starts)
    span = pcfg["_span"]
    t_root = np.broadcast_to(pcfg["_t_root"], (S, len(tree["root"]))).copy()
    kappa = np.full((S, 1), float(pcfg["kappa"]))
    n_px = int((tree["pix_node_parent"] >= 0).sum())
    if prof is None:
        prof = ContrastProfile([s["w_r"] for s in starts], [s["H"] for s in starts],
                       [pcfg["fall_width_start_s"]] * S, span,
                       **profile_settings(pcfg)).to(device)
    artery = ArterialComponent(tree, v_max, pcfg, t_root, kappa,
                        np.ones((S, n_px))).to(device)
    artery.clamp_roots()
    # a: the arterial-phase peak of y over the peak of the arterial curve
    with torch.no_grad():
        c = artery.nodes(clock_art, prof())                    # (S, F1, P)
        cpk = artery.at_pixels(c).max(1).values            # (S, N)
        ypk = y_art.max(0).values
        a0 = (ypk[None] / cpk.clamp(min=a0_floor)).clamp(min=1e-3)
        artery.a_raw.copy_(torch.as_tensor(_inv_softplus(a0.cpu().numpy()),
                                           dtype=torch.float32))
    return artery, prof


# Every parameter of one-start `new` from start `i` of `old`.
def copy_start(new, old, i):
    src = dict(old.named_parameters())
    with torch.no_grad():
        for name, p in new.named_parameters():
            s = src.get(name)
            if (s is not None and s.dim() >= 1 and s.shape[0] > i
                    and p.shape[0] == 1 and s.shape[1:] == p.shape[1:]):
                p.copy_(s[i:i + 1])


# ---------------------------------- stages ----------------------------------


# The sequence's onset, starting plateau, fit data, initial arrival times and anchor layout.
def _prepare(seq, pcfg, device, tree, arrival, v_max_mm_s=1000.0, root_earliest_s=-1.0):
    fit = np.asarray(seq.fit_idx, int)
    clock = seq.clock
    span = seq.duration
    arrival = need_arrival(seq, arrival)
    onset = onset_of(seq, arrival)
    sigma = onset["level"]["sigma"]
    if not sigma > 0:
        raise ValueError(f"{seq.subject} view {seq.view}: no noise in the fit frames")
    start = float(expected_max(len(seq.fit_idx)) * np.asarray([sigma])[0])   # what noise alone reaches
    y = seq.frames.numpy()[fit, 0]
    base0 = np.full(y.shape[1:], start)
    H0 = starting_plateau(tree, y, base0, clock[fit], span)
    v = {"seq": seq, "tree": tree, "onset": onset, "span": span, "H0": H0}
    v_max = None if bool(tree["no_spacing"]) else v_max_mm_s
    data = ArteryData(seq, tree, device)
    y_art = data.y[data.arterial]
    clock_art = clock[fit][data.arterial]
    t_root = starting_timing(tree, y[data.arterial], base0, clock_art,
                             onset["time"])
    q = {**pcfg, "_span": span, "_t_root": t_root}
    # every artery pixel's largest value over the fit frames
    q["_amp_peak"] = data.y.max(0).values.cpu().numpy()
    # no piece's root earlier than this before the recording's first frame
    earliest = float(clock[0]) + root_earliest_s
    n = len(tree["root"])
    lo = np.maximum(np.full(n, -np.inf), earliest)
    hi = np.maximum(np.full(n, np.inf), lo)
    q.update(_root_lo=lo, _root_hi=hi)
    q["_frames_phase"] = "paths"          # the search and first timing fit
    timing_class(q).prepare(q, tree, y[data.arterial], base0, clock_art, v_max,
                            earliest)
    v.update(v_max=v_max, data=data, y_art=y_art, clock_art=clock_art, q=q)
    return v


# The transport model of one sequence: multi-start, then arrival times, profile, residue parameters.
def fit_sequence(seq, tree, arrival, pcfg, device):
    run = TransportFit(_prepare(seq, pcfg, device, tree, arrival), pcfg, device)
    multistart(run)
    fit_arrival_times(run)
    fit_profile(run)
    return fit_residues(run)


# What the fitting stages share: the sequence's data, multi-start grid, T_root and profile.
class TransportFit:

    # The prepared sequence `v`, settings, T_root and multi-start grid.
    def __init__(self, v, pcfg, device):
        self.v, self.pcfg, self.device = v, pcfg, device
        self.origin = v["onset"]["time"]
        self.grid = [{"w_r": w, "H": min(h * v["H0"], v["span"])}
                     for w in [float(pcfg["rise_width_s"])] for h in pcfg["plateau_start_factors"]]

    # The arterial component of `starts` under a new (or the given) profile, as `art` and `prof`.
    def build(self, starts, prof=None):
        v = self.v
        self.art, self.prof = build_artery(v["tree"], v["q"], v["v_max"], starts, v["y_art"],
                                           v["clock_art"], self.device, prof)


# Multi-start over the starting plateau H on the artery pixels; the lowest loss is kept.
def multistart(run):
    pcfg, data = run.pcfg, run.v["data"]
    run.build(run.grid)
    fit_arrival_stage(run.art, data, run.prof, pcfg["search_steps"], pcfg["fit_lr"])
    # the search on every fit frame, so the winner and the arrival times are as
    # with the profile fitted on all of them
    s2 = fit_profile_stage(run.art, data, run.prof, pcfg["search_steps"], pcfg["fit_lr"],
                           arterial=False)
    run.chosen = int(np.argmin(np.asarray(s2[-1]["losses"])))
    # every start as fitted, for the arrival-time fit from the winner's state
    run.searched = (run.art, run.prof)


# Stage 1: the winner's arrival times fitted to the arterial-phase frames, then per segment.
def fit_arrival_times(run, timing_tolerance=0.01):
    pcfg = run.pcfg
    run.build([run.grid[run.chosen]])
    old_art, old_prof = run.searched
    copy_start(run.art, old_art, run.chosen)
    copy_start(run.prof, old_prof, run.chosen)
    run.art.clamp_roots()
    run.searched = None
    fit_arrival_stage(run.art, run.v["data"], run.prof, pcfg["fit_steps"], pcfg["fit_lr"],
                      tol=timing_tolerance)
    fit_segment_times(run)


# Arrival times per segment, started from the path fit, then segment_steps more steps.
def fit_segment_times(run, segment_steps=100):
    v, old = run.v, run.art
    with torch.no_grad():
        hand = {"travel": old.travel()[0].cpu().numpy().astype(float),
                "t_root": old.t_root[0].cpu().numpy().astype(float)}
    q = {**v["q"], "_frames_phase": "segments", "_handover": hand}
    run.art, _ = build_artery(v["tree"], q, v["v_max"], [run.grid[run.chosen]], v["y_art"],
                              v["clock_art"], run.device, run.prof)
    with torch.no_grad():
        run.art.a_raw.copy_(old.a_raw)
    run.art.clamp_roots()
    fit_arrival_stage(run.art, v["data"], run.prof, segment_steps, run.pcfg["fit_lr"])


# Stage 2: H, w_f and amplitudes at every fit frame; then fix the capillary-venous starts.
def fit_profile(run):
    fit_profile_stage(run.art, run.v["data"], run.prof, run.pcfg["fit_steps"], run.pcfg["fit_lr"])
    run.art.fix_cv_start({k: x.detach() for k, x in run.prof().items()})


# Stage 3: the transport model on the fitted arterial component, its residue parameters at every pixel.
def fit_residues(run):
    seq, art = run.v["seq"], run.art
    transport = transport_model(seq, run.pcfg, run.origin, profile=run.prof)
    transport.arterial = art
    transport = transport.to(run.device)
    start_artery_cv(transport, run.v["data"])
    freeze_profile(transport)
    requires(art.parameters(), False)
    fit = np.asarray(seq.fit_idx, int)
    solve_residues(transport, torch.tensor(seq.clock[fit], dtype=torch.float32, device=run.device),
                   seq.frames[seq.fit_idx].to(run.device))
    return transport


# -------------------- residue parameters (Gauss-Newton) ---------------------


# (q, dq/dd, dq/dm) of the box-residue response at times s from each pixel's origin.
def residue_terms(s, d, m, terms):
    H = terms[1]
    int1, a1 = profile_terms(s - d, *terms)
    int2, a2 = profile_terms(s - d - m, *terms)
    return (int1 - int2) / H, (a2 - a1) / H, a2 / H


# The pixel groups the residue solve sets: non-artery pixels, and the artery pixels' cv curves.
def residue_groups(transport, times, y):
    art = transport.arterial
    flat = y.reshape(y.shape[0], -1)
    idx = art.cv_idx
    prof = transport.a_in.profile()
    return [{"idx": idx, "y": flat[:, idx], "s": times[:, None] - transport.a_in.t0[0],
             "grid": True},
            {"idx": art.idx, "y": flat[:, art.idx] - art.curve(times, prof)[0],
             "s": times[:, None] - art.cv_start(prof)[None], "grid": False}]


# (lo, hi), each (3,): CBF, delay and MTT's range, just inside their bounds.
def residue_limits(residue, solve_edge=1e-4):
    lo = np.array([0.0, 0.0, residue.min_mtt])
    hi = np.array([residue.max_cbf, residue.max_delay, residue.max_mtt])
    edge = solve_edge * (hi - lo)
    device = residue.cbf_raw.device
    return (torch.as_tensor(lo + edge, dtype=torch.float32, device=device),
            torch.as_tensor(hi - edge, dtype=torch.float32, device=device))


# (N, 3) each pixel's best (CBF, delay, MTT) over a grid of delays and MTTs.
def grid_start(group, lo, hi, terms, solve_grid=(64, 24), solve_chunk=50000):
    y, s = group["y"], group["s"]
    delays = torch.linspace(float(lo[1]), float(hi[1]), solve_grid[0],
                            device=y.device)
    mtts = torch.logspace(math.log10(float(lo[2])), math.log10(float(hi[2])),
                          solve_grid[1], device=y.device)
    d, m = (a.reshape(-1) for a in torch.meshgrid(delays, mtts, indexing="ij"))
    q = residue_terms(s, d, m, terms)[0]                    # (n, G)
    qq = (q * q).sum(0).clamp(min=1e-12)
    out = []
    for part in y.split(solve_chunk, dim=1):
        yq = q.T @ part                                   # (G, N)
        cbf = (yq / qq[:, None]).clamp(float(lo[0]), float(hi[0]))
        at = (2 * cbf * yq - cbf * cbf * qq[:, None]).argmax(0)
        best = cbf[at, torch.arange(part.shape[1], device=y.device)]
        out.append(torch.stack([best, d[at], m[at]], 1))
    return torch.cat(out)


# (q, dq/dd, dq/dm, residuals (n, N), squared error (N,)) of the pixels' values x.
def residue_error(x, group, terms):
    q, qd, qm = residue_terms(group["s"], x[:, 1], x[:, 2], terms)
    pred = x[:, 0] * q + 0.0
    r = pred - group["y"]
    return q, qd, qm, r, (r * r).sum(0)


# x after `steps` per-pixel Levenberg-Marquardt steps, kept within (lo, hi).
def gauss_newton(x, group, lo, hi, terms, steps):
    lo, hi = (torch.cat([a, a.new_full((1,), v)])[:x.shape[1]]
              for a, v in ((lo, -math.inf), (hi, math.inf)))
    state = residue_error(x, group, terms)
    damp = x.new_full((x.shape[0],), 1e-2)
    for _ in range(steps):
        q, qd, qm, r, err = state
        J = torch.stack([q, x[:, 0] * qd, x[:, 0] * qm], 2).transpose(0, 1)   # (N, n, 3)
        JT = J.transpose(1, 2)
        A = JT @ J
        g = JT @ r.T[..., None]
        A = A + torch.diag_embed(damp[:, None] * A.diagonal(dim1=1, dim2=2)
                                 + 1e-7)
        step = torch.linalg.solve_ex(A, -g)[0][..., 0]
        trial = torch.minimum(torch.maximum(x + step, lo), hi)
        new = residue_error(trial, group, terms)
        better = new[4] < err
        x = torch.where(better[:, None], trial, x)
        state = tuple(torch.where(better, b, a)
                      for a, b in zip(state, new))
        damp = torch.where(better, (damp * 0.3).clamp(min=1e-6),
                           (damp * 4.0).clamp(max=1e6))
    return x


# Set the residue parameters to their per-pixel fit of y at times, all else held.
def solve_residues(transport, times, y, solve_steps=80):
    residue = transport.residue
    p = transport.a_in.params()
    terms = (p["w_r"], p["H"], p["w_f"])
    lo, hi = residue_limits(residue)
    with torch.no_grad():
        cbf, delay, mtt = transport.effective()
        for group in residue_groups(transport, times, y):
            idx = group["idx"]
            x = torch.stack([v[0].reshape(-1)[idx] for v in (cbf, delay, mtt)], 1)
            x[:, :3] = torch.minimum(torch.maximum(x[:, :3], lo), hi)
            if group["grid"]:
                other = grid_start(group, lo, hi, terms)
                better = (residue_error(other, group, terms)[4]
                          < residue_error(x, group, terms)[4])
                x = torch.where(better[:, None], other, x)
            x = gauss_newton(x, group, lo, hi, terms, solve_steps)
            set_residues(residue, idx, x)


# Set the residue parameters of pixels idx to x (N, 3).
def set_residues(residue, idx, x):
    # The logit of v's place in (lo, hi).
    def raw(v, lo, hi):
        return torch.logit(((v - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4))

    residue.cbf_raw[0].reshape(-1)[idx] = raw(x[:, 0], 0.0, residue.max_cbf)
    residue.delay_raw[0].reshape(-1)[idx] = raw(x[:, 1], 0.0, residue.max_delay)
    residue.mtt_raw[0].reshape(-1)[idx] = raw(x[:, 2], residue.min_mtt,
                                            residue.max_mtt)


# --------------------------------- the fit ----------------------------------


# The contrast transport model of the sequence fitted to its fit frames, from their maps and tree.
def fit_transport_model(cfg, seq, device, maps, tree):
    pcfg = dict(cfg["physics"])
    arrival = need_arrival(seq, int(maps["arrival"]) if int(maps["arrival"]) >= 0 else None)
    timed = len(tree.get("parent", [])) and (tree["pix_node_parent"] >= 0).any()
    if str(tree["skipped"]) or not timed:
        raise ValueError(f"{seq.subject} {seq.split_tag or 'dense'}: no timed artery tree in the fit "
                         "frames; the physics loss needs one")
    return fit_sequence(seq, tree, arrival, pcfg, device)
