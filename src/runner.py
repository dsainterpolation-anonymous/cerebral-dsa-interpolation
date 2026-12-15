"""One sequence, one protocol: build its artery trees and evaluation labels, fit the model, then write the
weights, the evaluation metrics and the interpolated video, as the config's output switches say."""

import time
from pathlib import Path

import numpy as np
import torch

from . import artery_maps, evaluation, metrics
from .arterial_tree import build_tree, label_inputs
from .data import NoWindow, held_out_offsets, load, video_clock, video_times
from .train import enabled, fit_nerv, predict
from .video import interpolation_video



# Folder of one run's outputs.
def run_dir(cfg, protocol, sequence, offset=None):
    method = "nerv-physics" if enabled(cfg) else "nerv"
    d = Path(cfg["train"]["out"]) / cfg["data"]["dataset"] / protocol / method / sequence
    return d if offset is None else d / f"o{offset}"


# The all-frame maps and tree; with scoring also the labels, their info and the dense reference.
def prepare_sequence(cfg, whole, masks, sequence, scoring):
    trees = build_tree(cfg, whole, masks)
    if not scoring:
        return trees, None
    inputs = label_inputs(cfg, whole, *trees)
    if inputs is None:
        raise SystemExit(f"{sequence}: no artery maps (no contrast found), nothing to score")
    raw = whole.raw
    lab, info = evaluation.build_labels(raw, tuple(cfg["data"]["size"]), inputs["labels"], whole.clock,
                                        inputs["text"], cfg["data"].get("zero_pixels"))
    lab = {k: np.asarray(v) for k, v in lab.items()}
    return trees, (lab, info, metrics.reference(lab, info, inputs["tree"], inputs["nearest"]))


# The model at the frame times and on a grid every `step` s (frame samples set to the frame predictions).
def sample(model, seq, step, device):
    with torch.no_grad():
        pred = predict(model, seq.times, device)
        times, at = video_times(seq, step)
        dense = predict(model, times, device)
        dense[torch.as_tensor(at)] = pred
    return dense


# Front index and arrival order, overall and per interval between fitted frames.
def interval_scores(c, ref, kept):
    sref = metrics.with_gap_ends(ref, kept) if kept is not None else ref
    prods = metrics.sample_products(c, sref)
    rows = metrics.front_index_rows(prods, sref)
    summary = {"front_index": metrics.pooled_front_index(rows),
               "arrival_order": metrics.arrival_order(prods, sref)}
    order = {int(t["fill"]): t for t in metrics.arrival_order_rows(prods, sref)}
    intervals = []
    for r in rows:
        t = order.get(int(r["hi"]))
        intervals.append({"lo": r["lo"], "hi": r["hi"], "t_lo": r["t_lo"], "t_hi": r["t_hi"],
                          "gap_s": r["gap_s"], "phase": r["phase"], "from_arrival": r["offset"],
                          "front_index": r["tree_front_index"], "front_index_weight": r["width_points"],
                          "arrival_order": t["order_rho"] if t else float("nan"),
                          "arrival_order_weight": t["order_points"] if t else 0})
    return summary, intervals


# The metrics of one fitted run (metrics.json) from its samples every metrics.STEP s.
def score_run(dense, seq, prepared, out, device, metric_step=0.1):
    lab, info, ref = prepared
    times, _ = video_clock(seq, metrics.STEP)
    if len(times) != len(ref["times"]) or not np.allclose(times, ref["times"]):
        raise ValueError(f"{seq.subject}: the run's sampling grid is not the reference's")
    c = evaluation.to_domain(np.asarray(dense[:, 0].numpy(), np.float32), seq.params,
                             info["reference"]["R"])
    heldout = seq.protocol == "heldout"
    kept, held, gaps = (seq.fit_idx, seq.held_idx, seq.gaps) if heldout else (None, None, None)
    cref, idx = metrics.coarser(ref, metric_step)
    summary, intervals = interval_scores(np.asarray(c)[idx], cref, kept)
    result = dict(summary)
    frames = []
    if heldout:
        tags = evaluation.held_out_tags(info, gaps)
        at = np.asarray(ref["at"], int)
        held_c = np.asarray(c[at[np.asarray(held, int)]], np.float32)
        frames = evaluation.score_held_out(held_c, tags, lab, info, device)
        after = [r for r in frames if r["phase"] != "before_arrival"]
        for key in ("psnr", "ssim", "artery_psnr"):
            result[key] = float(np.mean([r[key] for r in after])) if after else float("nan")
        tp, fp, fn = (sum(r.get(f"fill_{k}", 0) for r in after) for k in ("tp", "fp", "fn"))
        result["fill_f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fn > 0 else float("nan")
        result["held_out_frames"] = len(after)
    evaluation.write_json(out / "metrics.json", {"sampling_step_s": metric_step, "summary": result,
                                                 "intervals": intervals, "held_out_frames": frames})
    return result


# Fit one split of `whole` (its all-frame maps and tree: `whole_trees`) and write the outputs asked for.
def run_split(cfg, whole, masks, protocol, whole_trees, prepared, offset=None):
    subject, view = whole.subject, whole.view
    seq = load(cfg["data"], subject, view, protocol, offset or 0, raw=whole.raw)
    trees = build_tree(cfg, seq, masks) if protocol == "heldout" else whole_trees
    out = run_dir(cfg, protocol, f"{subject}_{view}", offset)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model, run_cfg = fit_nerv(cfg, seq, trees)
    device = next(model.parameters()).device
    print(f"  fitted in {time.perf_counter() - started:.0f} s -> {out}")
    o = cfg.get("output", {})
    samples = {}

    # The model sampled every `step` s, once per step.
    def sampled(step):
        if step not in samples:
            samples[step] = sample(model, seq, step, device)
        return samples[step]

    if o.get("save_weights", True):
        torch.save({"config": run_cfg, "size": list(seq.frames.shape[-2:]),
                    "model": model.state_dict()}, out / "weights.pt")
    if o.get("metrics", True):
        result = score_run(sampled(metrics.STEP), seq, prepared, out, device)
        print("  " + ", ".join(f"{k} {v:.3f}" for k, v in result.items()
                               if isinstance(v, float)))
    if o.get("video", True):
        step = float(o.get("video_step", metrics.STEP))
        dense = sampled(step)[:, 0].numpy()
        times, at = video_clock(seq, step)
        interpolation_video(seq, dense, times, at, out / "video.mp4", step,
                            "Ours" if enabled(cfg) else "NeRV")


# Run one sequence under one protocol (held-out: both offsets unless `offsets` is given).
def run_sequence(cfg, subject, view, protocol, offsets=None):
    sequence = f"{subject}_{view}"
    scoring = cfg.get("output", {}).get("metrics", True)
    whole = load(cfg["data"], subject, view, "dense")              # native frames read once
    masks = artery_maps.read_masks(cfg["data"], subject, view, whole.raw.shape)
    if protocol == "heldout":
        offsets = held_out_offsets(whole.n_frames) if offsets is None else offsets
    else:
        offsets = [None]
    whole_trees, prepared = prepare_sequence(cfg, whole, masks, sequence, scoring)
    for o in offsets:
        try:
            run_split(cfg, whole, masks, protocol, whole_trees, prepared, o)
        except NoWindow as exc:
            print(f"{sequence} offset {o}: {exc}; skipped")
