#!/usr/bin/env python3
"""Reconstruct ordered local RGB views with the original VGGT Gaussian checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.reconstruction import (DEFAULT_CHECKPOINT, DEFAULT_VGGT_MODEL,
                                  load_reconstruction_checkpoint, reconstruct_branch)
from vggt.models.vggt import VGGT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", type=Path, default=DEFAULT_VGGT_MODEL)
    parser.add_argument("--max-side", type=int, default=518)
    args = parser.parse_args()
    for path in args.images + [args.checkpoint]:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if not args.model.is_dir():
        parser.error(f"Model directory not found: {args.model}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = VGGT.from_pretrained(str(args.model), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    model.gaussian_head.frames_chunk_size = 1
    model.point_head = None
    model.track_head = None
    model.eval().requires_grad_(False).to(device)
    checkpoint = load_reconstruction_checkpoint(model, args.checkpoint)
    metrics, _ = reconstruct_branch(
        model, [str(path) for path in args.images], args.output,
        device, dtype, args.max_side, 0.01, 250000, 23,
    )
    metrics["checkpoint"] = checkpoint
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote {args.output / 'point_cloud.ply'}")


if __name__ == "__main__":
    main()

