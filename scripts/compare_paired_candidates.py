#!/usr/bin/env python3
"""Compare candidate rows from two paired internal-validation evaluations."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument("--reference-label", default="reference")
    return parser.parse_args()


def compare_rows(candidate: list[dict], reference: list[dict]) -> dict[str, float]:
    if len(candidate) != len(reference):
        raise ValueError(f"row count mismatch: {len(candidate)} != {len(reference)}")
    numeric = sorted(
        key
        for key in set(candidate[0]) & set(reference[0])
        if isinstance(candidate[0][key], (int, float))
        and isinstance(reference[0][key], (int, float))
    )
    result = {}
    for key in numeric:
        values = [float(left[key]) - float(right[key]) for left, right in zip(candidate, reference)]
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError(f"non-finite {key} delta")
        result[key] = statistics.mean(values)
    return result


def main() -> None:
    args = parse_args()
    candidate = json.loads(args.candidate.read_text())
    reference = json.loads(args.reference.read_text())
    result = {
        "protocol": "same_internal_validation_rows",
        "candidate": args.candidate_label,
        "reference": args.reference_label,
        "target_candidate_minus_reference": {},
        "condition_candidate_minus_reference": {},
    }
    for k in (1, 2, 4, 8):
        result["target_candidate_minus_reference"][f"k{k}"] = compare_rows(
            candidate["rows"][f"candidate_k{k}"],
            reference["rows"][f"candidate_k{k}"],
        )
        result["condition_candidate_minus_reference"][f"k{k}"] = compare_rows(
            candidate["condition_rows"][f"candidate_k{k}"],
            reference["condition_rows"][f"candidate_k{k}"],
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
