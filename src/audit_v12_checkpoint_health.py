import argparse
import json
from pathlib import Path

import torch


def tensor_health(prefix, value, rows):
    if torch.is_tensor(value):
        tensor = value.detach()
        finite = torch.isfinite(tensor)
        rows.append({
            "name": prefix,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "nonfinite": int((~finite).sum()),
            "maximum_absolute": (
                float(tensor[finite].abs().max()) if bool(finite.any()) else None
            ),
        })
    elif isinstance(value, dict):
        for key, item in value.items():
            tensor_health(f"{prefix}.{key}", item, rows)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            tensor_health(f"{prefix}.{index}", item, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    rows = []
    for key in ("unified_decoder", "field", "vggt_trainable", "optimizer"):
        tensor_health(key, state.get(key), rows)
    nonfinite = [row for row in rows if row["nonfinite"]]
    largest = sorted(
        (
            row for row in rows
            if row["maximum_absolute"] is not None
            and not row["name"].endswith(".step")
        ),
        key=lambda row: row["maximum_absolute"], reverse=True,
    )[:30]
    result = {
        "step": int(state.get("step", -1)),
        "tensor_count": len(rows),
        "nonfinite_tensor_count": len(nonfinite),
        "nonfinite": nonfinite[:100],
        "largest": largest,
    }
    if args.trace and args.trace.exists():
        trace = json.loads(args.trace.read_text())
        gradients = [float(row["gradient_norm"]) for row in trace if "gradient_norm" in row]
        result["trace_rows"] = len(trace)
        result["gradient_max"] = max(gradients)
        result["gradient_last100_max"] = max(gradients[-100:])
        result["gradient_last100_mean"] = sum(gradients[-100:]) / len(gradients[-100:])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
