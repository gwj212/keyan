#!/usr/bin/env python3
"""Build input/target/frozen/new visual audit sheets from aligned exports."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-target-new", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    size = args.size
    input_header = 24
    target_header = 24
    frozen_header = 20
    row_height = target_header + size
    args.output.mkdir(parents=True, exist_ok=True)

    for new_path in sorted(args.input_target_new.glob("*.png")):
        frozen_path = args.frozen / new_path.name
        if not frozen_path.exists():
            raise FileNotFoundError(f"Missing aligned frozen comparison: {frozen_path}")

        new_sheet = Image.open(new_path).convert("RGB")
        frozen_sheet = Image.open(frozen_path).convert("RGB")
        if new_sheet.width != 3 * size or frozen_sheet.width != 5 * size:
            raise ValueError(
                f"Unexpected panel dimensions for {new_path.name}: "
                f"new={new_sheet.size}, frozen={frozen_sheet.size}"
            )

        target_count = (new_sheet.height - row_height) // row_height
        if frozen_sheet.height != target_count * (frozen_header + size):
            raise ValueError(f"Target-row mismatch for {new_path.name}")

        rows = [new_sheet.crop((0, 0, 3 * size, row_height))]
        for index in range(target_count):
            new_y = row_height + index * row_height
            frozen_y = index * (frozen_header + size)
            target = new_sheet.crop(
                (0, new_y + target_header, size, new_y + target_header + size)
            )
            frozen = frozen_sheet.crop(
                (
                    2 * size,
                    frozen_y + frozen_header,
                    3 * size,
                    frozen_y + frozen_header + size,
                )
            )
            candidate = new_sheet.crop(
                (
                    2 * size,
                    new_y + target_header,
                    3 * size,
                    new_y + target_header + size,
                )
            )
            row = Image.new("RGB", (3 * size, row_height), "black")
            row.paste(target, (0, target_header))
            row.paste(frozen, (size, target_header))
            row.paste(candidate, (2 * size, target_header))
            draw = ImageDraw.Draw(row)
            draw.text(
                (3, 3),
                f"TARGET GT | FROZEN MODEL RENDER | ORDERED MULTI-SURFACE RENDER  target={index + 1}",
                fill="white",
            )
            rows.append(row)

        output = Image.new("RGB", (3 * size, len(rows) * row_height), "black")
        for index, row in enumerate(rows):
            output.paste(row, (0, index * row_height))
        output.save(args.output / new_path.name)


if __name__ == "__main__":
    main()
