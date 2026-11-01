#!/usr/bin/env python3
"""Pack normalized scene manifests or scene folders into WebDataset shards.

The source tree is never modified.  Each scene becomes one logical sample with
ordered image members plus a JSON metadata member.  TAR files are deliberately
left uncompressed because JPEG/PNG inputs are already compressed and sequential
reads are faster on shared filesystems.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tarfile
import time
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Legacy one-directory-per-scene root")
    source.add_argument("--manifest", type=Path, help="Normalized JSONL from build_manifest.py")
    parser.add_argument("--input-root", type=Path,
                        help="Raw root used to resolve paths in --manifest")
    parser.add_argument("--output", required=True, type=Path, help="New shard directory")
    parser.add_argument("--dataset", required=True, help="Dataset slug, e.g. co3dv2")
    parser.add_argument("--split", default="train", help="Dataset split")
    parser.add_argument("--max-shard-gb", type=float, default=1.0)
    parser.add_argument("--max-samples-per-shard", type=int, default=0)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--max-views", type=int, default=0,
                        help="0 preserves every image; positive values uniformly subsample")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--no-sha256", action="store_true")
    return parser.parse_args()


def sanitize_key(dataset: str, scene_rel: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9_-]+", "_", scene_rel).strip("_")[:80]
    digest = hashlib.sha1(scene_rel.encode("utf-8")).hexdigest()[:12]
    return f"{dataset}__{readable}__{digest}"


def scene_images(scene: Path) -> list[Path]:
    return sorted(
        p for p in scene.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def uniform_subsample(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or len(paths) <= limit:
        return paths
    if limit == 1:
        return [paths[len(paths) // 2]]
    last = len(paths) - 1
    indices = [round(i * last / (limit - 1)) for i in range(limit)]
    return [paths[i] for i in indices]


def tar_storage_size(size: int) -> int:
    return 512 + ((size + 511) // 512) * 512


def add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mtime = 0
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    archive.addfile(info, io.BytesIO(payload))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_image_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Manifest image escapes input root: {relative}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image suffix in manifest: {path}")
    return path


def iter_manifest_records(manifest: Path, root: Path):
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {manifest}:{line_number}") from exc
            relative_images = record.get("images")
            if not isinstance(relative_images, list) or not relative_images:
                raise ValueError(f"Missing images at {manifest}:{line_number}")
            images = [_safe_image_path(root, str(path)) for path in relative_images]
            metadata = dict(record)
            metadata["frame_names"] = [str(path) for path in relative_images]
            metadata["num_views"] = len(images)
            yield metadata, images


def iter_folder_records(source: Path, args: argparse.Namespace):
    scenes = sorted(p for p in source.iterdir() if p.is_dir())
    if not scenes:
        raise RuntimeError(f"No scene directories found in {source}")
    for scene in scenes:
        images = uniform_subsample(scene_images(scene), args.max_views)
        rel = scene.relative_to(source).as_posix()
        metadata = {
            "format_version": 1,
            "dataset": args.dataset,
            "split": args.split,
            "scene_id": rel,
            "sample_id": rel,
            "key": sanitize_key(args.dataset, rel),
            "num_views": len(images),
            "frame_names": [p.relative_to(scene).as_posix() for p in images],
        }
        yield metadata, images


def main() -> None:
    args = parse_args()
    if args.manifest and not args.input_root:
        raise ValueError("--input-root is required with --manifest")
    source = (args.input_root if args.manifest else args.input).expanduser().resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if args.input and (output == source or source in output.parents):
        raise ValueError("Output must not be the source directory or a child of it")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.tar")) or (output / "manifest.jsonl").exists():
        raise FileExistsError(f"Output already contains a packed dataset: {output}")

    if args.manifest:
        manifest_source = args.manifest.expanduser().resolve()
        if not manifest_source.is_file():
            raise FileNotFoundError(manifest_source)
        records = iter_manifest_records(manifest_source, source)
    else:
        manifest_source = None
        records = iter_folder_records(source, args)
    max_bytes = max(1, int(args.max_shard_gb * 1024**3))
    prefix = f"{args.dataset}-{args.split}"
    manifest_path = output / "manifest.jsonl"
    shard_records = []
    total_samples = total_images = total_source_bytes = 0
    skipped = []
    shard_index = -1
    shard_samples = shard_images = shard_source_bytes = 0
    shard_estimated_bytes = 1024
    archive = None
    temp_path = final_path = None
    seen_keys: set[str] = set()

    def close_shard() -> None:
        nonlocal archive, temp_path, final_path
        nonlocal shard_samples, shard_images, shard_source_bytes, shard_estimated_bytes
        if archive is None:
            return
        archive.close()
        os.replace(temp_path, final_path)
        record = {
            "name": final_path.name,
            "samples": shard_samples,
            "images": shard_images,
            "source_bytes": shard_source_bytes,
            "tar_bytes": final_path.stat().st_size,
        }
        if not args.no_sha256:
            record["sha256"] = sha256_file(final_path)
        shard_records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        archive = None

    def open_shard() -> None:
        nonlocal archive, temp_path, final_path, shard_index
        nonlocal shard_samples, shard_images, shard_source_bytes, shard_estimated_bytes
        shard_index += 1
        final_path = output / f"{prefix}-{shard_index:06d}.tar"
        temp_path = output / f".{final_path.name}.tmp"
        archive = tarfile.open(temp_path, mode="w", format=tarfile.PAX_FORMAT)
        shard_samples = shard_images = shard_source_bytes = 0
        shard_estimated_bytes = 1024

    started = time.time()
    try:
        with manifest_path.open("w", encoding="utf-8", newline="\n") as manifest:
            for metadata, images in records:
                if len(images) < args.min_views:
                    skipped.append({"scene_id": metadata.get("scene_id"),
                                    "reason": "too_few_views", "views": len(images)})
                    continue
                images = uniform_subsample(images, args.max_views)
                key = str(metadata.get("key") or sanitize_key(
                    args.dataset, str(metadata.get("sample_id") or metadata.get("scene_id"))))
                if key in seen_keys:
                    raise ValueError(f"Duplicate sample key: {key}")
                seen_keys.add(key)
                metadata = dict(metadata)
                metadata.update({
                    "format_version": 1,
                    "dataset": args.dataset,
                    "split": metadata.get("split", args.split),
                    "key": key,
                    "num_views": len(images),
                })
                meta_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                source_bytes = sum(p.stat().st_size for p in images)
                estimated = tar_storage_size(len(meta_bytes)) + sum(
                    tar_storage_size(p.stat().st_size) for p in images
                )
                must_rotate = archive is not None and shard_samples > 0 and (
                    shard_estimated_bytes + estimated > max_bytes
                    or (args.max_samples_per_shard > 0
                        and shard_samples >= args.max_samples_per_shard)
                )
                if must_rotate:
                    close_shard()
                if archive is None:
                    open_shard()

                for index, image_path in enumerate(images):
                    suffix = image_path.suffix.lower().lstrip(".")
                    add_bytes(archive, f"{key}.{index:04d}.{suffix}", image_path.read_bytes())
                add_bytes(archive, f"{key}.json", meta_bytes)

                record = {
                    "key": key,
                    "dataset": args.dataset,
                    "split": metadata["split"],
                    "scene_id": metadata.get("scene_id", key),
                    "sample_id": metadata.get("sample_id", metadata.get("scene_id", key)),
                    "views": len(images),
                    "source_bytes": source_bytes,
                    "shard": final_path.name,
                }
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_samples += 1
                total_images += len(images)
                total_source_bytes += source_bytes
                shard_samples += 1
                shard_images += len(images)
                shard_source_bytes += source_bytes
                shard_estimated_bytes += estimated
                if args.max_samples > 0 and total_samples >= args.max_samples:
                    break
        close_shard()
    except BaseException:
        if archive is not None:
            archive.close()
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise

    if total_samples == 0:
        raise RuntimeError("No valid samples were packed")

    summary = {
        "format": "webdataset-scene-v1",
        "dataset": args.dataset,
        "split": args.split,
        "source": str(source),
        "source_manifest": str(manifest_source) if manifest_source else None,
        "samples": total_samples,
        "images": total_images,
        "source_bytes": total_source_bytes,
        "shards": shard_records,
        "skipped": skipped,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (output / "dataset.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "shards.txt").write_text(
        "".join(record["name"] + "\n" for record in shard_records), encoding="utf-8"
    )
    if not args.no_sha256:
        (output / "sha256sums.txt").write_text(
            "".join(f"{record['sha256']}  {record['name']}\n" for record in shard_records),
            encoding="utf-8",
        )
    print(json.dumps({k: summary[k] for k in ("samples", "images", "source_bytes", "elapsed_seconds")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
