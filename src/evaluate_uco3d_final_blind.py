#!/usr/bin/env python3
"""One-shot final evaluation of the frozen uCO3D visibility-complement model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

import train_visibility_complement_field as tvc
from uco3d_real_k_adapter import UCO3DRealKAdapter


EXPECTED_BLIND_HASH = "25f55af58d9d4750649ed4a1ee8978e2c2f3fecf4888c45a389752334fc659e5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--blind-protocol", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage2a", type=Path,
        default=Path("/root/genvggt360/outputs/stage2a_full_v4/best.pt"),
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    final_summary = args.output / "summary.json"
    if final_summary.exists():
        raise RuntimeError("Final blind summary already exists; refusing a second evaluation")

    config = json.loads(args.config.read_text())
    if int(config["steps"]) != 7700 or int(config["train_scenes"]) != 7700:
        raise RuntimeError("Only the frozen formal 7700-scene configuration is allowed")
    if [int(value) for value in config["condition_counts"]] != [1, 2, 4, 8]:
        raise RuntimeError("Frozen K protocol mismatch")

    blind = json.loads(args.blind_protocol.read_text())
    if blind.get("sealed") is not True or len(blind.get("records", [])) != 300:
        raise RuntimeError("Expected the sealed 300-sequence blind manifest")
    records = []
    for item in blind["records"]:
        record = dict(item)
        record["scene"] = item["sequence_name"]
        records.append(record)
    blind_hash = hashlib.sha256(
        "\n".join(sorted(record["sequence_name"] for record in records)).encode()
    ).hexdigest()
    if blind_hash != EXPECTED_BLIND_HASH:
        raise RuntimeError(f"Blind manifest hash mismatch: {blind_hash}")

    selection = {
        "status": "frozen_before_final_blind_evaluation",
        "selected_model": "visibility7700_validcanvas_objopacity050_v1",
        "config_sha256": sha256_file(args.config),
        "field_sha256": sha256_file(args.field),
        "blind_ids_sha256": blind_hash,
        "condition_counts": [1, 2, 4, 8],
        "blind_scenes": 300,
        "valid_canvas": True,
        "model_selection_complete": True,
        "post_blind_tuning_allowed": False,
        "test_split_accessed": True,
        "test_used_for_tuning": False,
    }
    (args.output / "frozen_selection_manifest.json").write_text(
        json.dumps(selection, indent=2) + "\n"
    )
    (args.output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")

    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    protocol = {
        "source": "uco3d_vggt360_v1",
        "seed": seed,
        "train_scenes": [],
        "validation_scenes": records,
        "leakage_guards": {"test_split_read": True, "blind_images_opened": True},
    }
    tvc.UCO3D_ADAPTER = UCO3DRealKAdapter(
        args.uco3d_root, records, image_size=518, load_teacher_gaussians=False
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    loader_args = SimpleNamespace(
        stage2a=args.stage2a,
        initial_field=args.field,
        initial_object_head=Path("/nonexistent"),
    )
    model, field, warm_start = tvc.load_model_and_field(loader_args, config, device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    result = tvc.paired_evaluate(
        model, field, records, protocol, config, args.output, device, dtype
    )
    elapsed = time.perf_counter() - started
    result.update({
        "status": "final_blind_evaluation",
        "split": "blind_test",
        "blind_ids_sha256": blind_hash,
        "test_split_accessed": True,
        "test_used_for_tuning": False,
        "post_blind_tuning_allowed": False,
    })
    (args.output / "paired_blind.json").write_text(json.dumps(result, indent=2) + "\n")
    # Remove the internal-validation filename emitted by the shared evaluator to
    # prevent an ambiguous split label in the final artifact directory.
    (args.output / "paired_validation.json").unlink(missing_ok=True)
    summary = {
        "status": "final_blind_evaluation",
        "split": "blind_test",
        "blind_scenes": len(records),
        "condition_counts": [1, 2, 4, 8],
        "validation_metrics": result["metrics"],
        "validation_deltas": result["deltas"],
        "trainable_parameters": sum(p.numel() for p in field.parameters()),
        "completion_gaussian_proposals": int(config["object_query_count"])
        + int(config["background_query_count"]),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "elapsed_seconds": elapsed,
        "warm_started_parameters": warm_start,
        "blind_ids_sha256": blind_hash,
        "valid_canvas": True,
        "real_input_only": True,
        "mvgen_instantiated": False,
        "oracle_proposal_mask_used": False,
        "test_split_accessed": True,
        "test_used_for_tuning": False,
        "post_blind_tuning_allowed": False,
    }
    final_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print("FINAL_BLIND_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
