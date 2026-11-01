from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from vggt.data.adapters import get_adapter
from vggt.data.webdataset_scene import (
    MixedSceneTarDataset,
    SceneTarDataset,
    iter_tar_samples,
    load_mix_config,
)


LAYOUTS = {
    "co3dv2": "apple/sequence_001/images",
    "dl3dv": "scene_001/images_4",
    "scannetpp": "data/scene_001/dslr/resized_images",
    "arkitscenes": "Training/41000001/lowres_wide",
    "blendedmvs": "scene_001/blended_images",
    "unreal4k": "scene_001/left",
    "wildrgbd": "bottle/object_001/rgb",
    "hypersim": "scenes/ai_001_001/images/scene_cam_01_final_preview",
    "objaverse": "renders/uid_001/images",
}


def make_images(directory: Path, count: int = 6) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        Image.new("RGB", (24 + index, 20), (index * 20, 40, 80)).save(
            directory / f"{index:04d}.jpg", quality=85
        )


class AdapterTests(unittest.TestCase):
    def test_all_nine_adapters_discover_documented_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dataset, layout in LAYOUTS.items():
                dataset_root = root / dataset
                make_images(dataset_root / layout)
                scenes = list(get_adapter(dataset).discover(dataset_root, min_views=5))
                self.assertEqual(len(scenes), 1, dataset)
                self.assertEqual(len(scenes[0].images), 6, dataset)

    def test_prepare_smoke_for_all_nine_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dataset, layout in LAYOUTS.items():
                raw = root / "raw" / dataset
                output = root / "output" / dataset
                make_images(raw / layout)
                subprocess.run([
                    sys.executable, str(REPO_ROOT / "scripts" / "prepare_dataset.py"),
                    "--dataset", dataset,
                    "--raw-root", str(raw),
                    "--output-root", str(output),
                    "--profile", "smoke",
                ], check=True, capture_output=True, text=True)
                report = json.loads(
                    (output / "preparation_report.json").read_text(encoding="utf-8")
                )
                self.assertEqual(report["status"], "pass", dataset)
                self.assertEqual(report["samples"], 1, dataset)


class PipelineTests(unittest.TestCase):
    def test_manifest_pack_validate_and_rank_partition(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            raw = work / "raw"
            for scene_index in range(4):
                make_images(raw / "apple" / f"sequence_{scene_index:03d}" / "images", 7)
            manifest = work / "manifest.jsonl"
            shards = work / "shards"
            subprocess.run([
                sys.executable, str(REPO_ROOT / "scripts" / "build_manifest.py"),
                "--dataset", "co3dv2", "--root", str(raw), "--output", str(manifest),
                "--min-views", "5", "--max-views", "20", "--max-samples", "4",
            ], check=True, capture_output=True, text=True)
            subprocess.run([
                sys.executable, str(REPO_ROOT / "scripts" / "pack_webdataset.py"),
                "--manifest", str(manifest), "--input-root", str(raw),
                "--output", str(shards), "--dataset", "co3dv2",
                "--min-views", "5", "--max-views", "20",
                "--max-samples-per-shard", "1",
            ], check=True, capture_output=True, text=True)
            subprocess.run([
                sys.executable, str(REPO_ROOT / "scripts" / "validate_webdataset.py"),
                "--shards", str(shards), "--expected-dataset", "co3dv2",
                "--min-views", "5", "--max-views", "20", "--verify-sha256",
            ], check=True, capture_output=True, text=True)

            tar_paths = sorted(str(path) for path in shards.glob("*.tar"))
            self.assertEqual(len(tar_paths), 4)
            keys = [next(iter_tar_samples(path))["key"] for path in tar_paths]
            self.assertEqual(len(keys), len(set(keys)))

            rank0 = SceneTarDataset(
                tar_paths, rank=0, world_size=2, workers_per_rank=1,
                shuffle_buffer=0, repeat=False,
            )
            rank1 = SceneTarDataset(
                tar_paths, rank=1, world_size=2, workers_per_rank=1,
                shuffle_buffer=0, repeat=False,
            )
            keys0 = {sample["key"] for sample in rank0}
            keys1 = {sample["key"] for sample in rank1}
            self.assertFalse(keys0 & keys1)
            self.assertEqual(keys0 | keys1, set(keys))

            summary = json.loads((shards / "dataset.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["samples"], 4)
            self.assertEqual(summary["images"], 28)
            self.assertEqual(len((shards / "sha256sums.txt").read_text().splitlines()), 4)

            os.environ["VGGT_TEST_WDS_ROOT"] = str(work)
            mix_path = work / "mix.yaml"
            mix_path.write_text(json.dumps({
                "samples_per_epoch": 20,
                "sources": [
                    {"name": "source_a", "weight": 3, "shards": "$VGGT_TEST_WDS_ROOT/shards"},
                    {"name": "source_b", "weight": 1, "shards": "$VGGT_TEST_WDS_ROOT/shards"},
                ],
            }), encoding="utf-8")
            mix = load_mix_config(mix_path)
            mixed = MixedSceneTarDataset(
                mix, rank=0, world_size=1, workers_per_rank=1,
                shuffle_buffer=0, seed=7,
            )
            stream = iter(mixed)
            mixed_samples = [next(stream) for _ in range(20)]
            self.assertEqual({sample["mix_source"] for sample in mixed_samples},
                             {"source_a", "source_b"})


if __name__ == "__main__":
    unittest.main()
