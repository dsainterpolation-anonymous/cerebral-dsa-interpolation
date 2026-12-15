"""The physics-informed NeRV fit of one sequence: the data loss, and the physics loss that ties the
NeRV's rate of change to the contrast transport model corrected by the residual e."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import jvp

from .model import build, start_output, time_levels, top_frequency
from .transport import freeze_profile, reusing, trainable
from .transport_fit import fit_transport_model


# Seed torch and pick the device.
def setup(seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Learning rate: linear warm-up, then cosine decay.
def lr_at(step, total, base_lr, warmup_frac):
    warm = max(int(total * warmup_frac), 1)
    if step < warm:
        return base_lr * (step + 1) / warm
    progress = (step - warm) / max(total - warm, 1)
    return base_lr * 0.5 * (1 + np.cos(np.pi * progress))


# Set the scheduled rate on every group not marked fixed_lr.
def set_lr(opt, lr):
    for group in opt.param_groups:
        if not group.get("fixed_lr"):
            group["lr"] = lr


# The data loss L_data: 0.7 L1 + 0.3 (1 - SSIM).
def data_loss():
    from pytorch_msssim import ssim
    from pytorch_msssim.ssim import _fspecial_gauss_1d
    wins = {}

    # SSIM's 11-tap Gaussian window, built once per shape, device and dtype.
    def window(x):
        key = (x.shape[1], x.dim(), x.device, x.dtype)
        if key not in wins:
            wins[key] = _fspecial_gauss_1d(11, 1.5).repeat(
                [x.shape[1]] + [1] * (x.dim() - 1)).to(x.device, x.dtype)
        return wins[key]
    return lambda p, t: (0.7 * F.l1_loss(p, t) + 0.3 * (
        1 - ssim(p, t, data_range=1.0, win=window(p))))


# One epoch of shuffled index batches, drawn as a shuffled DataLoader draws them.
def epoch_batches(n, batch_size, device="cpu"):
    torch.empty((), dtype=torch.int64).random_()     # the loader's base seed
    g = torch.Generator()
    g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
    return torch.randperm(n, generator=g).to(device).split(batch_size)


# L = L_data + lambda L_phys (L_data alone when lambda is 0).
def objective(model, t, target, loss_fn, seq=None, transport=None, pcfg=None, lam=0.0,
              slopes=None, clock=None):
    loss = loss_fn(model(t).float(), target)
    if transport is None or lam <= 0:
        return loss, None
    tau = collocation(clock, pcfg["per_interval"])
    res = physics_loss(model, transport, seq, tau, slopes)
    return loss + lam * res, res.detach()


# Adam over the NeRV, and over the residue parameters at their own rate.
def optimiser(model, lr, transport=None, pcfg=None):
    groups = [{"params": list(model.parameters()), "lr": lr}]
    if transport is not None and trainable(transport):
        groups.append({"params": trainable(transport), "lr": pcfg["residue_lr"], "fixed_lr": True})
    return torch.optim.Adam(groups)


# The transport model fitted to the sequence; only its residue parameters still learn (None: no physics).
def physics_setup(cfg, seq, device, trees):
    pcfg = settings(cfg)
    if not enabled(cfg):
        return None, pcfg
    transport = fit_transport_model(cfg, seq, device, *trees)
    freeze_profile(transport)
    for p in transport.arterial.parameters():
        p.requires_grad_(False)
    print(f"  transport model fitted: physics weight {pcfg['weight']}")
    return transport, pcfg


# The config with the time code set for this run (encoding levels from its duration).
def with_time_code(cfg, seq):
    m = cfg["model"]
    base, span = float(m["pe_base"]), float(seq.duration)
    levels = time_levels(span, base)
    return {**cfg, "model": {**m, "pe_levels": levels, "time_code_span": span,
                             "time_code_omega": top_frequency(span, levels, base)}}


# Predictions (T, 1, H, W) at the given model times, in chunks.
def predict(model, times, device, chunk=8):
    return torch.cat([model(times[i:i + chunk].to(device)).cpu() for i in range(0, len(times), chunk)])


# Fit a NeRV to `seq`'s fit frames (`trees`: their maps and tree, for physics); returns (model, config).
def fit_nerv(cfg, seq, trees=None):
    tcfg = cfg["train"]
    device = setup(tcfg["seed"])
    cfg = with_time_code(cfg, seq)
    fit_frames = seq.frames[seq.fit_idx]
    model = build({**cfg["model"], "size": tuple(seq.frames.shape[-2:])})
    n = fit_frames.shape[0] * fit_frames.shape[2] * fit_frames.shape[3]
    mean = (fit_frames.double().sum(dim=(0, 2, 3)) / n).tolist()[0]
    model = start_output(model, mean).to(device)
    m = cfg["model"]
    print(f"{seq.subject} view {seq.view}: {seq.n_frames} frames, fit {seq.fit_idx.tolist()}, "
          f"held out {seq.held_idx.tolist()}, {m['pe_levels']} encoding levels, "
          f"size {tuple(seq.frames.shape[-2:])}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

    transport, pcfg = physics_setup(cfg, seq, device, trees)
    fit = {"t": seq.times[seq.fit_idx].to(device), "frame": fit_frames.to(device)}
    n_fit, batch_size = len(fit["t"]), tcfg["batch_size"]
    loss_fn = data_loss()
    opt = optimiser(model, tcfg["lr"], transport, pcfg)
    total_steps = int(tcfg["steps"])
    slopes = residual_data(seq, device, transport) if transport is not None else None
    clock = torch.as_tensor(seq.clock, dtype=torch.float32, device=device)
    every = int(pcfg["every_n_steps"]) if transport is not None else 1

    step, lam = 0, 0.0
    while step < total_steps:
        for idx in epoch_batches(n_fit, batch_size, device):
            if step == total_steps:
                break
            lam = lambda_at(step, total_steps, pcfg) if transport is not None else 0.0
            on = lam > 0 and (step + 1) % every == 0          # the physics loss on one step in `every`
            set_lr(opt, lr_at(step, total_steps, tcfg["lr"], tcfg["warmup_frac"]))
            loss, res = objective(model, fit["t"][idx], fit["frame"][idx], loss_fn, seq, transport,
                                  pcfg, lam * every if on else 0.0, slopes, clock)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % tcfg["log_every"] == 0 or step == total_steps:
                print(f"  step {step:6d}  loss {loss.item():.5f}"
                      + (f"  physics weight {lam:.3g}" if transport is not None else ""))
    return model, cfg


# ------------------------------- physics loss -------------------------------


# The physics block of a config, checked.
def settings(cfg):
    out = dict(cfg.get("physics") or {})
    s, f, e = (float(out[k]) for k in ("start_frac", "full_frac", "end_frac"))
    if not (0 <= s <= f <= e <= 1 and s < e):
        raise ValueError("start_frac, full_frac and end_frac must satisfy "
                         f"0 <= start <= full <= end <= 1, start < end; got {s}, {f}, {e}")
    k = out["every_n_steps"]
    if int(k) != k or k < 1:
        raise ValueError(f"every_n_steps must be a positive integer, got {k!r}")
    return out


# Whether physics is on: its weight (lambda) above 0.
def enabled(cfg):
    return float((cfg.get("physics") or {}).get("weight", 0)) > 0


# Collocation times: `per_interval` uniform draws inside every interval of the clock `c` (a tensor).
def collocation(c, per_interval):
    base = c[:-1].repeat_interleave(per_interval)
    width = (c[1:] - c[:-1]).repeat_interleave(per_interval)
    return base + torch.rand(len(base), device=c.device) * width


# dC/dt of the decoder at clock times tau, per second, by forward-mode autodiff.
def decoder_rate(model, seq, tau):
    unit = seq.duration
    t = tau / unit
    _, d = jvp(model, (t,), (torch.ones_like(t),))
    return d.float() / unit


# The fit frames' clock times and the frames' slope between consecutive fit frames.
def frame_slopes(seq, device):
    idx = np.sort(np.asarray(seq.fit_idx, int))
    c = torch.as_tensor(seq.clock[idx], dtype=torch.float32,
                        device=device)
    f = seq.frames[torch.as_tensor(idx)].to(device)
    return {"clock": c,
            "slope": (f[1:] - f[:-1]) / (c[1:] - c[:-1]).view(-1, 1, 1, 1)}


# `slopes` plus each artery pixel's gate start per interval: its arterial front, clamped.
def gate_residual(slopes, transport, frac_min):
    art = transport.arterial
    with torch.no_grad():
        front = (art.t_root[0, art.node_piece] + art.travel()[0])[art.pix_node]
    c = slopes["clock"]
    lo, hi = c[:-1, None], c[1:, None]
    start = torch.minimum(torch.maximum(front[None].to(c.dtype), lo),
                          hi - float(frac_min) * (hi - lo))
    return {**slopes, "gate_start": start, "gate_idx": art.idx.to(c.device)}


# The data of the residual e: frame slopes, gated on the artery pixels by the arterial fronts.
def residual_data(seq, device, transport, level_gate_min=0.2):
    return gate_residual(frame_slopes(seq, device), transport, level_gate_min)


# (n, V, H, W) de/dt: the frames' slope less the transport model's over each tau's interval, gated.
def residual_rate(transport, slopes, tau):
    c = slopes["clock"]
    k = torch.searchsorted(c, tau.contiguous(), right=True) - 1
    inside = ((k >= 0) & (k < len(c) - 1)).to(tau.dtype)
    kk = k.clamp(0, len(c) - 2)
    kc = transport.curve(c)
    model_slope = (kc[1:] - kc[:-1]) / (c[1:] - c[:-1]).view(-1, 1, 1, 1)
    de = (slopes["slope"] - model_slope)[kk]
    de = gated(de, slopes, tau, kk)
    return de * inside.view(-1, 1, 1, 1)


# de zero on each artery pixel before its gate start, its interval total kept.
def gated(de, slopes, tau, kk):
    c, start, idx = slopes["clock"], slopes["gate_start"][kk], \
        slopes["gate_idx"]
    lo, hi = c[kk][:, None], c[kk + 1][:, None]
    w = (tau[:, None] >= start).to(de.dtype) * (hi - lo) / (hi - start)
    flat = de.reshape(de.shape[0], -1).clone()
    flat[:, idx] = flat[:, idx] * w
    return flat.reshape(de.shape)


# L_phys: MSE of the NeRV's rate of change against the corrected model's, dC/dt + de/dt.
def physics_loss(model, transport, seq, tau, slopes):
    d = decoder_rate(model, seq, tau)
    with reusing():            # what is frozen computed once
        rate = transport.rate(tau) + residual_rate(transport, slopes, tau)
    return F.mse_loss(d, rate)


# lambda at `step` of `total`: 0, a linear ramp up to weight, weight, then 0 from end_frac.
def lambda_at(step, total, pcfg):
    p = step / max(total, 1)
    s, f, w = pcfg["start_frac"], pcfg["full_frac"], pcfg["weight"]
    if p <= s or p >= float(pcfg["end_frac"]):
        return 0.0
    if p >= f or f <= s:
        return w
    return w * (p - s) / (f - s)
