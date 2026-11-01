"""Streaming reader for scene-oriented WebDataset TAR shards.

The implementation deliberately depends only on PyTorch and the Python
standard library.  The produced TAR files follow WebDataset's key/suffix
convention and can also be consumed by the upstream ``webdataset`` package.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import re
import tarfile
from collections import deque
from pathlib import Path
from typing import Iterable, Iterator

from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from vggt.data.config_io import expand_path, load_config


_NUMERIC_BRACE = re.compile(r"\{(-?\d+)\.\.(-?\d+)\}")
_IMAGE_SUFFIXES = {"jpg", "jpeg", "png", "webp"}


def _expand_numeric_brace(pattern: str) -> list[str]:
    match = _NUMERIC_BRACE.search(pattern)
    if match is None:
        return [pattern]
    start_text, end_text = match.groups()
    start, end = int(start_text), int(end_text)
    width = max(len(start_text.lstrip("-")), len(end_text.lstrip("-")))
    step = 1 if end >= start else -1
    expanded = []
    for value in range(start, end + step, step):
        sign = "-" if value < 0 else ""
        token = sign + str(abs(value)).zfill(width)
        replaced = pattern[: match.start()] + token + pattern[match.end() :]
        expanded.extend(_expand_numeric_brace(replaced))
    return expanded


def expand_shards(spec: str | os.PathLike | Iterable[str]) -> list[str]:
    """Resolve directories, glob patterns, brace patterns, lists, and .txt files."""
    if isinstance(spec, (str, os.PathLike)):
        specs = [str(spec)]
    else:
        specs = [str(item) for item in spec]

    resolved: list[str] = []
    for raw in specs:
        raw = os.path.expandvars(os.path.expanduser(raw.strip()))
        if not raw:
            continue
        path = Path(raw)
        if path.is_dir():
            resolved.extend(str(p.resolve()) for p in sorted(path.rglob("*.tar")))
            continue
        if path.is_file() and path.suffix.lower() in {".txt", ".list"}:
            base = path.resolve().parent
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                child = Path(os.path.expandvars(os.path.expanduser(line)))
                if not child.is_absolute():
                    child = base / child
                resolved.extend(expand_shards(str(child)))
            continue
        for expanded in _expand_numeric_brace(raw):
            matches = sorted(glob.glob(expanded))
            if matches:
                resolved.extend(str(Path(p).resolve()) for p in matches if p.endswith(".tar"))
            elif Path(expanded).is_file() and expanded.endswith(".tar"):
                resolved.append(str(Path(expanded).resolve()))

    unique = list(dict.fromkeys(resolved))
    if not unique:
        raise FileNotFoundError(f"No .tar shards matched: {spec}")
    return unique


def _member_key_suffix(name: str) -> tuple[str, str] | None:
    base = Path(name).name
    if "." not in base or base.startswith("."):
        return None
    key, suffix = base.split(".", 1)
    return (key, suffix.lower()) if key and suffix else None


def iter_tar_samples(shard_path: str) -> Iterator[dict]:
    """Yield contiguous WebDataset samples from one uncompressed TAR shard."""
    with tarfile.open(shard_path, mode="r:*") as archive:
        current_key = None
        fields: dict[str, bytes] = {}
        for member in archive:
            if not member.isfile():
                continue
            parsed = _member_key_suffix(member.name)
            if parsed is None:
                continue
            key, suffix = parsed
            if current_key is not None and key != current_key:
                yield _decode_scene_sample(current_key, fields, shard_path)
                fields = {}
            current_key = key
            extracted = archive.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Cannot read {member.name} from {shard_path}")
            fields[suffix] = extracted.read()
        if current_key is not None:
            yield _decode_scene_sample(current_key, fields, shard_path)


def _decode_scene_sample(key: str, fields: dict[str, bytes], shard_path: str) -> dict:
    image_items = sorted(
        ((suffix, payload) for suffix, payload in fields.items()
         if suffix.rsplit(".", 1)[-1] in _IMAGE_SUFFIXES),
        key=lambda item: item[0],
    )
    if not image_items:
        raise ValueError(f"Sample {key!r} in {shard_path} has no images")
    metadata = {}
    json_payload = fields.get("json") or fields.get("meta.json")
    if json_payload is not None:
        metadata = json.loads(json_payload.decode("utf-8"))
    return {
        "key": key,
        "dataset": metadata.get("dataset", "unknown"),
        "scene_id": metadata.get("scene_id", key),
        "images": [payload for _, payload in image_items],
        "image_names": [name for name, _ in image_items],
        "metadata": metadata,
        "shard": shard_path,
    }


def _shuffle_buffer(stream: Iterable[dict], size: int, rng: random.Random) -> Iterator[dict]:
    if size <= 1:
        yield from stream
        return
    buffer: list[dict] = []
    for sample in stream:
        if len(buffer) < size:
            buffer.append(sample)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = sample
    rng.shuffle(buffer)
    yield from buffer


class SceneTarDataset(IterableDataset):
    """Infinite or finite scene stream partitioned across DDP ranks and workers."""

    def __init__(
        self,
        shards: str | os.PathLike | Iterable[str],
        *,
        rank: int,
        world_size: int,
        workers_per_rank: int,
        shuffle_buffer: int = 128,
        seed: int = 42,
        repeat: bool = True,
    ) -> None:
        super().__init__()
        self.shards = expand_shards(shards)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.workers_per_rank = max(1, int(workers_per_rank))
        self.shuffle_buffer = max(0, int(shuffle_buffer))
        self.seed = int(seed)
        self.repeat = bool(repeat)

        total_consumers = self.world_size * self.workers_per_rank
        if len(self.shards) < total_consumers:
            raise ValueError(
                f"Need at least {total_consumers} shards for {self.world_size} ranks x "
                f"{self.workers_per_rank} loader workers, but found {len(self.shards)}. "
                "Create more shards or lower WDS_NUM_WORKERS."
            )

    def __iter__(self) -> Iterator[dict]:
        info = get_worker_info()
        local_worker = info.id if info is not None else 0
        actual_workers = info.num_workers if info is not None else 1
        if actual_workers != self.workers_per_rank:
            raise RuntimeError(
                f"Configured workers_per_rank={self.workers_per_rank}, actual={actual_workers}"
            )
        global_worker = self.rank * actual_workers + local_worker
        total_consumers = self.world_size * actual_workers
        assigned = self.shards[global_worker::total_consumers]
        if not assigned:
            raise RuntimeError(f"No shards assigned to global worker {global_worker}")

        pass_index = 0
        while True:
            rng = random.Random(self.seed + global_worker * 1_000_003 + pass_index * 97_409)
            shard_order = list(assigned)
            rng.shuffle(shard_order)

            def sample_stream():
                for shard in shard_order:
                    yield from iter_tar_samples(shard)

            yield from _shuffle_buffer(sample_stream(), self.shuffle_buffer, rng)
            if not self.repeat:
                break
            pass_index += 1


def load_mix_config(path: str | os.PathLike) -> dict:
    """Load a weighted multi-dataset WebDataset configuration."""
    config_path = Path(path).expanduser().resolve()
    config = load_config(config_path)
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("WebDataset mix config needs a non-empty 'sources' list")
    normalized = []
    for index, source in enumerate(sources):
        if not isinstance(source, dict) or not source.get("shards"):
            raise ValueError(f"Mix source {index} needs a 'shards' specification")
        raw_spec = expand_path(str(source["shards"]), base=config_path.parent)
        weight = float(source.get("weight", 1.0))
        if weight <= 0:
            raise ValueError(f"Mix source {index} has non-positive weight {weight}")
        normalized.append({
            "name": str(source.get("name") or f"source_{index}"),
            "weight": weight,
            "shards": expand_shards(raw_spec),
        })
    return {
        "path": str(config_path),
        "samples_per_epoch": int(config.get("samples_per_epoch", 0)),
        "sources": normalized,
    }


class MixedSceneTarDataset(IterableDataset):
    """Weighted infinite stream across independently sharded datasets.

    Source selection is with replacement, so small datasets remain available
    even when the cluster has more consumers than that source has shards.
    """

    def __init__(
        self,
        mix_config: dict,
        *,
        rank: int,
        world_size: int,
        workers_per_rank: int,
        shuffle_buffer: int = 128,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.sources = mix_config["sources"]
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.workers_per_rank = max(1, int(workers_per_rank))
        self.shuffle_buffer = max(0, int(shuffle_buffer))
        self.seed = int(seed)

    def _source_stream(self, source: dict, source_index: int, global_worker: int):
        pass_index = 0
        shards = source["shards"]
        while True:
            rng = random.Random(
                self.seed + source_index * 10_000_019
                + global_worker * 1_000_003 + pass_index * 97_409
            )
            shard_order = list(shards)
            rng.shuffle(shard_order)
            offset = global_worker % len(shard_order)
            shard_order = shard_order[offset:] + shard_order[:offset]

            def sample_stream():
                for shard in shard_order:
                    yield from iter_tar_samples(shard)

            yield from _shuffle_buffer(sample_stream(), self.shuffle_buffer, rng)
            pass_index += 1

    def __iter__(self) -> Iterator[dict]:
        info = get_worker_info()
        local_worker = info.id if info is not None else 0
        actual_workers = info.num_workers if info is not None else 1
        if actual_workers != self.workers_per_rank:
            raise RuntimeError(
                f"Configured workers_per_rank={self.workers_per_rank}, actual={actual_workers}"
            )
        global_worker = self.rank * actual_workers + local_worker
        rng = random.Random(self.seed + 2_000_003 * global_worker)
        weights = [float(source["weight"]) for source in self.sources]
        streams = [
            iter(self._source_stream(source, index, global_worker))
            for index, source in enumerate(self.sources)
        ]
        while True:
            source_index = rng.choices(range(len(streams)), weights=weights, k=1)[0]
            sample = next(streams[source_index])
            sample["mix_source"] = self.sources[source_index]["name"]
            yield sample


def build_scene_loader(
    shards: str | os.PathLike | Iterable[str],
    *,
    rank: int,
    world_size: int,
    num_workers: int = 2,
    prefetch_factor: int = 2,
    shuffle_buffer: int = 128,
    seed: int = 42,
) -> tuple[DataLoader, list[str]]:
    workers = max(0, int(num_workers))
    dataset = SceneTarDataset(
        shards,
        rank=rank,
        world_size=world_size,
        workers_per_rank=max(1, workers),
        shuffle_buffer=shuffle_buffer,
        seed=seed,
        repeat=True,
    )
    kwargs = {
        "dataset": dataset,
        "batch_size": None,
        "num_workers": workers,
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    loader = DataLoader(**kwargs)
    return loader, dataset.shards


def build_mixed_scene_loader(
    mix_config: dict,
    *,
    rank: int,
    world_size: int,
    num_workers: int = 2,
    prefetch_factor: int = 2,
    shuffle_buffer: int = 128,
    seed: int = 42,
) -> tuple[DataLoader, dict]:
    workers = max(0, int(num_workers))
    dataset = MixedSceneTarDataset(
        mix_config,
        rank=rank,
        world_size=world_size,
        workers_per_rank=max(1, workers),
        shuffle_buffer=shuffle_buffer,
        seed=seed,
    )
    kwargs = {
        "dataset": dataset,
        "batch_size": None,
        "num_workers": workers,
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    return DataLoader(**kwargs), mix_config


def infer_sample_count(shards: Iterable[str]) -> int | None:
    """Read packer sidecars when all shards share a single output directory."""
    shard_paths = [Path(p).resolve() for p in shards]
    parents = {p.parent for p in shard_paths}
    if len(parents) != 1:
        return None
    summary_path = next(iter(parents)) / "dataset.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return int(summary["samples"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
