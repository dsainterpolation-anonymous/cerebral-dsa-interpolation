"""Fit NeRV + physics (or plain NeRV) to one DSA sequence and write its weights, metrics and video.

    python run.py --config configs/isles.yaml --subject sub-stroke0001 --view a --protocol heldout
    python run.py --config configs/tair.yaml --subject tair-00011 --view a

--protocol dense (default): every frame fitted; heldout: every other frame held out, both offsets (or --offset 0|1).
--physics-weight 0 gives plain NeRV. The output switches default to the config's `output` section.
"""

import argparse
from pathlib import Path

import yaml

from src.runner import run_sequence


# Command-line arguments.
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--view", required=True)
    ap.add_argument("--protocol", choices=["dense", "heldout"], default="dense")
    ap.add_argument("--offset", type=int, choices=[0, 1], help="heldout: one offset only")
    ap.add_argument("--physics-weight", type=float, help="the physics loss weight (0: plain NeRV)")
    ap.add_argument("--steps", type=int, help="NeRV training steps")
    ap.add_argument("--size", type=int, help="square image side")
    ap.add_argument("--out", help="output folder (train.out)")
    for name in ("save-weights", "metrics", "video"):
        ap.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=None)
    return ap.parse_args()


# Read a YAML config, then apply (section, key, value) overrides in order.
def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    for section, key, value in overrides:
        cfg.setdefault(section, {})[key] = value
    return cfg


# The config with the command line's overrides.
def run_config(args):
    overrides = []
    if args.physics_weight is not None:
        overrides.append(("physics", "weight", args.physics_weight))
    if args.steps is not None:
        overrides.append(("train", "steps", args.steps))
    if args.size is not None:
        overrides.append(("data", "size", [args.size, args.size]))
    if args.out is not None:
        overrides.append(("train", "out", args.out))
    for name in ("save_weights", "metrics", "video"):
        if getattr(args, name) is not None:
            overrides.append(("output", name, getattr(args, name)))
    return load_config(args.config, overrides)


if __name__ == "__main__":
    args = parse_args()
    run_sequence(run_config(args), args.subject, args.view, args.protocol,
                 None if args.offset is None else [args.offset])
