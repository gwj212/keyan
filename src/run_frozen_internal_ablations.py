"""Run inference-time ablations for a frozen visibility-complement field.

The runner never opens the blind protocol.  It reuses the training script's
certified internal-validation loader with ``steps=0`` and changes one
inference-time component at a time.  Training-loss ablations are deliberately
excluded because they require a separately trained checkpoint.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ABLATIONS = {
    "no_completion": {
        "object_opacity_multiplier": 0.0,
        "background_opacity_multiplier": 0.0,
    },
    "object_only": {"background_opacity_multiplier": 0.0},
    "background_only": {"object_opacity_multiplier": 0.0},
    "no_visibility_gate": {"disable_visibility_gate": True},
    "no_k_adaptive_background_opacity": {"background_opacity_k_power": 0.0},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--validation-scenes", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(args.base_config.read_text())
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "base_config": str(args.base_config),
        "field": str(args.field),
        "validation_scenes": args.validation_scenes,
        "blind_split_accessed": False,
        "ablations": {},
    }
    for name, changes in ABLATIONS.items():
        output = args.output_root / name
        config_path = args.output_root / f"{name}.json"
        config = dict(base)
        config.update(changes)
        config.update({
            "steps": 0,
            "validation_scenes": args.validation_scenes,
            "protocol_note": (
                f"Frozen internal-validation ablation: {name}; blind split sealed."
            ),
        })
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        manifest["ablations"][name] = {
            "changes": changes,
            "config": str(config_path),
            "output": str(output),
        }
        if (output / "summary.json").exists():
            continue
        output.mkdir(parents=True, exist_ok=True)
        command = [
            args.python,
            "src/train_visibility_complement_field.py",
            "--config", str(config_path),
            "--output", str(output),
            "--initial-field", str(args.field),
            "--uco3d-root", str(args.uco3d_root),
            "--uco3d-protocol-dir", str(args.uco3d_protocol_dir),
        ]
        with (output / "run.log").open("a") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    (args.output_root / "ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
