#!/usr/bin/env python3
"""Resumably download the public Google Scanned Objects models from Gazebo Fuel.

This script only acquires source assets. It never selects models using downstream
evaluation results. A later, deterministic mesh/camera audit is responsible for
creating the sealed external benchmark protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


API_ROOT = "https://fuel.gazebosim.org/1.0/GoogleResearch"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-page", type=int, default=100)
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--retry-wait", type=float, default=5.0)
    return parser.parse_args()


def fetch_json(url: str) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": "genvggt360-gso/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def list_models(per_page: int) -> list[dict]:
    models: list[dict] = []
    page = 1
    while True:
        query = urllib.parse.urlencode({"page": page, "per_page": per_page})
        batch = fetch_json(f"{API_ROOT}/models?{query}")
        if not isinstance(batch, list):
            raise RuntimeError(f"Unexpected model-list payload on page {page}")
        models.extend(batch)
        if len(batch) < per_page:
            break
        page += 1
    unique = {item["name"]: item for item in models}
    return [unique[name] for name in sorted(unique)]


def archive_url(name: str) -> str:
    return f"{API_ROOT}/models/{urllib.parse.quote(name, safe='')}.zip"


def valid_zip(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None and len(archive.infolist()) > 0
    except (OSError, zipfile.BadZipFile):
        return False


def download_one(model: dict, output: Path, retries: int, retry_wait: float) -> dict:
    name = model["name"]
    destination = output / "archives" / f"{name}.zip"
    partial = destination.with_suffix(".zip.part")
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = int(model.get("filesize") or 0)
    if valid_zip(destination):
        return {"name": name, "status": "cached", "bytes": destination.stat().st_size}

    for attempt in range(1, retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "genvggt360-gso/1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(archive_url(name), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                status = getattr(response, "status", 200)
                mode = "ab" if offset and status == 206 else "wb"
                if mode == "wb":
                    offset = 0
                with partial.open(mode) as handle:
                    shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)
            if expected and partial.stat().st_size != expected:
                raise IOError(
                    f"short download for {name}: {partial.stat().st_size} != {expected}"
                )
            os.replace(partial, destination)
            if not valid_zip(destination):
                os.replace(destination, partial)
                raise zipfile.BadZipFile(f"integrity check failed for {name}")
            return {"name": name, "status": "downloaded", "bytes": destination.stat().st_size}
        except (OSError, urllib.error.URLError, zipfile.BadZipFile) as error:
            if attempt == retries:
                return {"name": name, "status": "failed", "error": repr(error)}
            time.sleep(retry_wait * min(attempt, 12))
    raise AssertionError("unreachable")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    models = list_models(args.per_page)
    source_manifest = {
        "source": f"{API_ROOT}/models",
        "owner": "GoogleResearch",
        "license_policy": "per-model metadata; expected CC BY 4.0",
        "model_count": len(models),
        "total_declared_bytes": sum(int(item.get("filesize") or 0) for item in models),
        "models": models,
    }
    write_json(args.output / "source_manifest.json", source_manifest)

    results: list[dict] = []
    for index, model in enumerate(models, start=1):
        result = download_one(model, args.output, args.retries, args.retry_wait)
        results.append(result)
        write_json(
            args.output / "download_state.json",
            {
                "completed": index,
                "total": len(models),
                "failed": sum(item["status"] == "failed" for item in results),
                "results": results,
            },
        )
        print(f"[{index:04d}/{len(models):04d}] {model['name']}: {result['status']}", flush=True)

    failed = [item for item in results if item["status"] == "failed"]
    digest = hashlib.sha256(
        "\n".join(item["name"] for item in models).encode("utf-8")
    ).hexdigest()
    write_json(
        args.output / "download_summary.json",
        {
            "model_count": len(models),
            "model_names_sha256": digest,
            "complete": not failed,
            "failed": failed,
            "downloaded_bytes": sum(
                int(item.get("bytes") or 0) for item in results if item["status"] != "failed"
            ),
        },
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
