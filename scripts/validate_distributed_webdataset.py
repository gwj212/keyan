#!/usr/bin/env python3
"""Validate non-overlapping WebDataset assignment across torchrun ranks/workers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch.distributed as dist
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt.data.webdataset_scene import SceneTarDataset, expand_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", default="gloo", choices=("gloo", "nccl"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "RANK" not in os.environ:
        raise RuntimeError("Launch with torchrun, not plain python")
    dist.init_process_group(args.backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    workers = max(0, args.workers)
    shard_paths = expand_shards(args.shards)
    dataset = SceneTarDataset(
        shard_paths,
        rank=rank,
        world_size=world_size,
        workers_per_rank=max(1, workers),
        shuffle_buffer=0,
        seed=42,
        repeat=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=workers,
        persistent_workers=False,
    )
    local_keys = [sample["key"] for sample in loader]
    gathered: list[list[str] | None] = [None] * world_size
    dist.all_gather_object(gathered, local_keys)
    if rank == 0:
        flat = [key for keys in gathered if keys is not None for key in keys]
        if len(flat) != len(set(flat)):
            raise RuntimeError("Duplicate sample keys were read by different rank/worker consumers")
        report = {
            "status": "pass",
            "world_size": world_size,
            "workers_per_rank": workers,
            "shards": len(shard_paths),
            "samples": len(flat),
            "samples_per_rank": [len(keys or []) for keys in gathered],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
