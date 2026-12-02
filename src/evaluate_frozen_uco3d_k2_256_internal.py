#!/usr/bin/env python3
"""Evaluate the frozen VGGT-G baseline/completion pair on an internal K=2 subset.

This wrapper changes evaluation resolution only so the frozen pair can be
compared with MVSplat at its official 256px resolution.  It never trains,
updates weights, or accesses the sealed/final test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import train_visibility_complement_field as tv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenes", type=int, default=8)
    parser.add_argument("--render-size", type=int, default=256)
    parser.add_argument("--target-views", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    config = json.loads(args.config.read_text())
    config.update(
        {
            "condition_counts": [2],
            "render_size": int(args.render_size),
            "target_views": int(args.target_views),
            "validation_scenes": int(args.validation_scenes),
        }
    )
    protocol = tv.load_uco3d_protocol(args.protocol_dir)
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("external test split is not certified sealed")
    records = tv.balanced_validation_records(
        protocol["validation_scenes"], int(args.validation_scenes)
    )
    tv.UCO3D_ADAPTER = tv.UCO3DRealKAdapter(
        args.uco3d_root,
        records,
        image_size=518,
        load_teacher_gaussians=False,
    )

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    load_args = SimpleNamespace(
        stage2a=args.stage2a,
        initial_field=args.field,
        initial_object_head=Path("/__unused_nonexistent_object_head__.pt"),
    )
    torch.manual_seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    model, field, warm_start = tv.load_model_and_field(load_args, config, device)
    result = tv.paired_evaluate(
        model, field, records, protocol, config, args.output, device, dtype
    )
    resolved = {
        "evaluation": "frozen_vggtg_completion_internal_k2_256_v1",
        "evaluation_only": True,
        "weights_unchanged": True,
        "internal_only": True,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "condition_counts": [2],
        "render_size": int(args.render_size),
        "target_views_per_scene": int(args.target_views),
        "scene_selection": "balanced_prefix",
        "selected_scenes": [record["scene"] for record in records],
        "field_checkpoint": str(args.field),
        "stage2a_checkpoint": str(args.stage2a),
        "warm_start": warm_start,
        "metrics": result["metrics"],
        "deltas": result["deltas"],
    }
    (args.output / "summary.json").write_text(json.dumps(resolved, indent=2) + "\n")
    (args.output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
