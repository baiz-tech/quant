"""Command line entry points for standalone packs."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import CalibrationState, calibrate, pack, quantize
from .artifact import FORMATS
from .models import SIGNATURES


def batches(path: Path) -> Iterator[dict[str, torch.Tensor]]:
    for row in json.loads(path.read_text())["samples"]:
        file = (path.parent / row["file"]).resolve()
        if not file.is_relative_to(path.parent.resolve()):
            raise ValueError("Sample outside manifest directory")
        yield load_file(file)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quant")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("calibrate", "quantize", "pack", "inspect"):
        cmd = sub.add_parser(name)
        if name == "inspect":
            cmd.add_argument("path", type=Path)
            continue
        cmd.add_argument("--checkpoint", required=True, type=Path)
        cmd.add_argument("--output", required=True, type=Path)
        if name == "pack":
            cmd.add_argument("--calibration-state", required=True, type=Path)
            continue
        cmd.add_argument("--encoder", required=True, choices=SIGNATURES)
        cmd.add_argument("--method", required=True, choices=FORMATS)
        cmd.add_argument("--calibration", required=True, type=Path)
        cmd.add_argument("--samples", type=int, default=32)
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--seed", type=int, default=7)
        cmd.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        state = CalibrationState._read(args.path, "pack")
        print(json.dumps(state.manifest, indent=2))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.command == "pack":
        pack(
            CalibrationState.load(args.calibration_state),
            checkpoint=args.checkpoint,
            output=args.output,
        )
        return
    params = {
        "checkpoint": args.checkpoint,
        "encoder": args.encoder,
        "method": args.method,
        "samples": batches(args.calibration),
        "max_samples": args.samples,
        "device": args.device,
        "seed": args.seed,
        "config": json.loads(args.config.read_text()) if args.config else None,
    }
    if args.command == "calibrate":
        calibrate(**params).save(args.output)
    else:
        quantize(**params, output=args.output)
