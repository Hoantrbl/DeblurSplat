"""Stage-specific CLI. Unsupported options are rejected by argparse."""

import argparse
from pathlib import Path

from .paper import STEPS, THRESHOLD, WARMUP


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="deblursplat")
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "init", "train", "run", "evaluate"):
        cmd = commands.add_parser(stage)
        cmd.add_argument("scene", type=Path)
        cmd.add_argument("output", type=Path)
        if stage in {"init", "run"}:
            cmd.add_argument("--checkpoint", default="naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt")
        if stage in {"init", "run", "train"}:
            cmd.add_argument("--seed", type=int, default=42)
        if stage in {"run", "train", "evaluate"}:
            cmd.add_argument("--steps", type=int, default=STEPS)
        if stage in {"run", "train"}:
            cmd.add_argument("--warmup", type=int, default=WARMUP)
        if stage in {"prepare", "run"}:
            cmd.add_argument("--threshold", type=float, default=THRESHOLD)
        if stage == "evaluate":
            cmd.add_argument("--cameras", type=Path, help="Independent camera manifest for NVS")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.stage in {"prepare", "run"}:
        from .data import prepare

        prepare(args.scene, args.output / "edi", args.threshold)
    if args.stage in {"init", "run"}:
        from .geometry import initialize

        initialize(args.scene, args.output, args.checkpoint, args.seed)
    if args.stage in {"train", "run"}:
        from .train import train

        train(args.scene, args.output, args.steps, args.warmup, args.seed)
    if args.stage == "evaluate":
        from .evaluate import evaluate

        evaluate(args.scene, args.output, args.steps, args.cameras)


if __name__ == "__main__":
    main()
