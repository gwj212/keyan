"""Common discovery contract for raw multi-view datasets.

Adapters deliberately stop at scene/sequence discovery.  They do not convert
camera conventions or introduce geometry supervision: the current training
method consumes only ordered RGB images and samples five views at runtime.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_EXCLUDES = {
    "depth", "depths", "mask", "masks", "normal", "normals", "semantic",
    "semantics", "instance", "instances", "confidence", "disparity",
    "optical_flow", "flow", "albedo",
}


def natural_key(path: Path) -> list[tuple[int, object]]:
    return [
        (0, int(token)) if token.isdigit() else (1, token.lower())
        for token in re.split(r"(\d+)", path.as_posix())
    ]


def immediate_images(directory: Path) -> list[Path]:
    try:
        entries = list(directory.iterdir())
    except (OSError, PermissionError):
        return []
    return sorted(
        (path for path in entries if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )


def infer_split(path: Path) -> str:
    tokens = {part.lower() for part in path.parts}
    if tokens & {"test", "testing", "test_set", "testset"}:
        return "test"
    if tokens & {"val", "valid", "validation", "val_set", "valset"}:
        return "val"
    return "train"


@dataclass(frozen=True)
class SceneCandidate:
    scene_id: str
    image_dir: Path
    images: tuple[Path, ...]
    split: str = "train"
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetAdapter:
    name: str
    preferred_image_dirs: tuple[str, ...]
    path_hints: tuple[str, ...] = ()
    exclude_tokens: tuple[str, ...] = tuple(sorted(DEFAULT_EXCLUDES))
    description: str = ""

    def _is_preferred(self, directory: Path) -> bool:
        lowered = directory.name.lower()
        full = directory.as_posix().lower()
        names = {name.lower() for name in self.preferred_image_dirs}
        return lowered in names or any(hint.lower() in full for hint in self.path_hints)

    def _is_rgb_directory(self, directory: Path) -> bool:
        tokens = {part.lower() for part in directory.parts}
        if tokens & set(self.exclude_tokens):
            return False
        full = directory.as_posix().lower()
        return not any(f"/{token}/" in f"/{full}/" for token in self.exclude_tokens)

    def discover(
        self,
        root: Path,
        *,
        min_views: int = 5,
        max_scenes: int = 0,
    ) -> Iterator[SceneCandidate]:
        root = root.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)

        preferred: list[tuple[Path, list[Path]]] = []
        fallback: list[tuple[Path, list[Path]]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                name for name in dirnames
                if not name.startswith(".") and name.lower() not in self.exclude_tokens
            )
            directory = Path(dirpath)
            if not self._is_rgb_directory(directory):
                continue
            images = sorted(
                (directory / name for name in filenames
                 if Path(name).suffix.lower() in IMAGE_SUFFIXES),
                key=natural_key,
            )
            if len(images) < min_views:
                continue
            item = (directory, images)
            if self._is_preferred(directory):
                preferred.append(item)
            else:
                fallback.append(item)
            if max_scenes > 0 and (
                len(preferred) >= max_scenes
                or (not preferred and len(fallback) >= max_scenes)
            ):
                break

        selected = preferred if preferred else fallback
        seen: set[str] = set()
        for directory, images in sorted(selected, key=lambda item: natural_key(item[0])):
            relative = directory.relative_to(root).as_posix()
            scene_id = relative or root.name
            if scene_id in seen:
                continue
            seen.add(scene_id)
            yield SceneCandidate(
                scene_id=scene_id,
                image_dir=directory,
                images=tuple(images),
                split=infer_split(directory.relative_to(root)),
                metadata={"adapter": self.name, "image_dir": relative},
            )
            if max_scenes > 0 and len(seen) >= max_scenes:
                break


def make_windows(
    images: Sequence[Path],
    *,
    min_views: int,
    max_views: int,
    stride: int,
) -> list[tuple[Path, ...]]:
    """Split a long ordered sequence into deterministic candidate-view windows."""
    ordered = tuple(images)
    if len(ordered) < min_views:
        return []
    if max_views <= 0 or len(ordered) <= max_views:
        return [ordered]
    stride = max(1, stride or max_views)
    last_start = len(ordered) - max_views
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    return [ordered[start:start + max_views] for start in starts]
