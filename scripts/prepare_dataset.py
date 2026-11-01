#!/usr/bin/env python3
"""One-command raw dataset inspection, normalization, packing, and validation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt.data.adapters import get_adapter
from vggt.data.config_io import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--profile", "--mode", dest="profile", default="smoke",
                        choices=("smoke", "small", "medium", "full"))
    parser.add_argument("--split", default="train", choices=("train", "val", "test", "all"))
    parser.add_argument("--registry", type=Path,
                        default=REPO_ROOT / "configs" / "datasets.yaml")
    parser.add_argument("--no-sha256", action="store_true")
    return parser.parse_args()


def run(command: list[str], log_path: Path) -> None:
    printable = " ".join(command)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {printable}\n")
        log.flush()
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True)
    if process.returncode:
        raise RuntimeError(f"Command failed ({process.returncode}); see {log_path}: {printable}")


def main() -> None:
    args = parse_args()
    started = time.time()
    raw_root = args.raw_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    adapter = get_adapter(args.dataset)
    registry = load_config(args.registry)
    datasets = registry.get("datasets", {})
    if adapter.name not in datasets:
        raise KeyError(f"{adapter.name} is missing from {args.registry}")
    profile_path = REPO_ROOT / "configs" / "scales" / f"{args.profile}.yaml"
    profile = load_config(profile_path)

    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output is not empty: {output_root}. Use a new profile/run directory; "
            "raw data and previous shards are never overwritten."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    reports = output_root / "reports"
    shards = output_root / "shards"
    reports.mkdir()
    log_path = reports / "prepare.log"
    manifest = output_root / "manifest.jsonl"
    summary_path = output_root / "preparation_report.json"

    max_samples = int(profile.get("max_samples_per_dataset", 0))
    max_views = int(profile.get("max_views", 20))
    min_views = int(profile.get("min_views", 5))
    stride = int(profile.get("window_stride", max_views))
    decode_images = int(profile.get("inspect_decode_images", 20))
    decode_samples = int(profile.get("validate_decode_samples", 20))
    shard_gb = float(profile.get("max_shard_gb", 1.0))
    max_samples_per_shard = int(profile.get("max_samples_per_shard", 0))

    report = {
        "status": "running",
        "dataset": adapter.name,
        "profile": args.profile,
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "registry_entry": datasets[adapter.name],
        "commands_log": str(log_path),
    }
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        inspect_command = [
            sys.executable, str(REPO_ROOT / "scripts" / "inspect_raw_dataset.py"),
            "--dataset", adapter.name, "--root", str(raw_root),
            "--min-views", str(min_views), "--decode-images", str(decode_images),
            "--report", str(reports / "inspection.json"),
        ]
        if max_samples > 0:
            inspect_command.extend(["--max-scenes", str(max_samples)])
        run(inspect_command, log_path)
        build_command = [
            sys.executable, str(REPO_ROOT / "scripts" / "build_manifest.py"),
            "--dataset", adapter.name, "--root", str(raw_root),
            "--output", str(manifest), "--split", args.split,
            "--min-views", str(min_views), "--max-views", str(max_views),
            "--window-stride", str(stride),
            "--report", str(reports / "manifest.json"),
        ]
        if max_samples > 0:
            build_command.extend(["--max-samples", str(max_samples)])
        run(build_command, log_path)

        pack_command = [
            sys.executable, str(REPO_ROOT / "scripts" / "pack_webdataset.py"),
            "--manifest", str(manifest), "--input-root", str(raw_root),
            "--output", str(shards), "--dataset", adapter.name,
            "--split", args.split, "--min-views", str(min_views),
            "--max-views", str(max_views), "--max-shard-gb", str(shard_gb),
            "--max-samples-per-shard", str(max_samples_per_shard),
        ]
        if args.no_sha256:
            pack_command.append("--no-sha256")
        run(pack_command, log_path)

        validate_command = [
            sys.executable, str(REPO_ROOT / "scripts" / "validate_webdataset.py"),
            "--shards", str(shards), "--decode-samples", str(decode_samples),
            "--min-views", str(min_views), "--max-views", str(max_views),
            "--expected-dataset", adapter.name,
            "--report", str(reports / "webdataset.json"),
        ]
        if not args.no_sha256:
            validate_command.append("--verify-sha256")
        run(validate_command, log_path)

        dataset_summary = json.loads((shards / "dataset.json").read_text(encoding="utf-8"))
        report.update({
            "status": "pass",
            "samples": dataset_summary["samples"],
            "images": dataset_summary["images"],
            "shards": len(dataset_summary["shards"]),
            "shards_list": str(shards / "shards.txt"),
            "elapsed_seconds": round(time.time() - started, 3),
        })
    except Exception as exc:
        report.update({
            "status": "failed",
            "error": str(exc),
            "elapsed_seconds": round(time.time() - started, 3),
        })
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise

    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
