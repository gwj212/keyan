#!/usr/bin/env python3
"""Internal-only uCO3D evaluation adapter for the official MVSplat checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--mvsplat-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-scenes", type=int, default=1)
    parser.add_argument("--validation-scenes", type=int, default=1)
    parser.add_argument("--target-views", type=int, default=4)
    parser.add_argument("--source-size", type=int, default=518)
    parser.add_argument("--native-size", type=int, default=256)
    parser.add_argument(
        "--selection",
        choices=("representative", "protocol_prefix", "balanced_prefix"),
        default="representative",
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def representative_records(records: list[dict], count: int) -> list[dict]:
    if count <= 0:
        return []
    ordered = sorted(
        records,
        key=lambda item: (
            item["geometry_audit"]["foreground_ratio_median"],
            item["sequence_name"],
        ),
    )
    positions = [0.5] if count == 1 else np.linspace(0.1, 0.9, count)
    chosen = []
    used_categories = set()
    for position in positions:
        target = int(round(float(position) * (len(ordered) - 1)))
        candidates = sorted(
            range(len(ordered)),
            key=lambda index: (
                abs(index - target),
                ordered[index]["category"] in used_categories,
                ordered[index]["sequence_name"],
            ),
        )
        record = next(ordered[index] for index in candidates if ordered[index] not in chosen)
        chosen.append(record)
        used_categories.add(record["category"])
    return chosen


def balanced_prefix_records(records: list[dict], count: int) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    selected = []
    round_index = 0
    categories = sorted(groups)
    while len(selected) < count:
        added = False
        for category in categories:
            if round_index < len(groups[category]) and len(selected) < count:
                selected.append(groups[category][round_index])
                added = True
        if not added:
            break
        round_index += 1
    return selected


def w2c4(view: dict) -> torch.Tensor:
    matrix = torch.eye(4, dtype=torch.float32)
    matrix[:3] = torch.as_tensor(view["extrinsic"], dtype=torch.float32)
    return matrix


def c2w(view: dict) -> torch.Tensor:
    return torch.linalg.inv(w2c4(view))


def normalized_intrinsics(view: dict) -> torch.Tensor:
    matrix = torch.as_tensor(view["intrinsic"], dtype=torch.float32).clone()
    matrix[0] /= float(view["width"])
    matrix[1] /= float(view["height"])
    return matrix


def view_batch(
    images: torch.Tensor,
    views: list[dict],
    native_size: int,
    device: torch.device,
) -> dict:
    images = F.interpolate(
        images.float(),
        (native_size, native_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[None].to(device)
    count = len(views)
    return {
        "image": images,
        "extrinsics": torch.stack([c2w(view) for view in views])[None].to(device),
        "intrinsics": torch.stack([normalized_intrinsics(view) for view in views])[None].to(device),
        "near": torch.ones((1, count), dtype=torch.float32, device=device),
        "far": torch.full((1, count), 100.0, dtype=torch.float32, device=device),
        "index": torch.tensor(
            [[int(view["frame_number"]) for view in views]],
            dtype=torch.int64,
            device=device,
        ),
    }


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    active = mask.astype(bool)
    if active.sum() == 0:
        return float("nan")
    return float(values[active].mean())


def region_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    ssim_map: np.ndarray,
    lpips_map: np.ndarray,
) -> dict:
    error = prediction - target
    squared = np.mean(error * error, axis=2)
    absolute = np.mean(np.abs(error), axis=2)
    mse = masked_mean(squared, mask)
    return {
        "psnr": float(-10.0 * math.log10(max(mse, 1e-12))),
        "ssim": masked_mean(ssim_map, mask),
        "lpips": masked_mean(lpips_map, mask),
        "l1": masked_mean(absolute, mask),
        "black_rate": masked_mean(prediction.mean(axis=2) < 0.02, mask),
        "pixels": int(mask.astype(bool).sum()),
    }


def save_panel(
    path: Path,
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    scene: str,
    frame: int,
) -> None:
    invalid = ~valid.astype(bool)
    target_display = target.copy()
    prediction_display = prediction.copy()
    target_display[invalid] = 0.35
    prediction_display[invalid] = 0.35
    error = np.abs(prediction - target).mean(axis=2)
    heat = cv2.applyColorMap(
        (np.clip(error / 0.5, 0, 1) * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    heat[invalid] = 0.35
    row = np.concatenate((target_display, prediction_display, heat), axis=1)
    row = np.clip(row * 255.0, 0, 255).astype(np.uint8)
    header = np.zeros((24, row.shape[1], 3), dtype=np.uint8)
    panel = Image.fromarray(np.concatenate((header, row), axis=0), mode="RGB")
    draw = ImageDraw.Draw(panel)
    draw.text(
        (5, 5),
        f"valid GT | official MVSplat re10k | abs error   {scene} frame={frame}",
        fill="white",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)


def load_model(mvsplat_root: Path, checkpoint: Path, device: torch.device):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

    with initialize_config_dir(version_base=None, config_dir=str(mvsplat_root / "config")):
        cfg_dict = compose(config_name="main", overrides=["+experiment=re10k", "mode=test"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    encoder, visualizer = get_encoder(cfg.model.encoder)
    kwargs = {
        "optimizer_cfg": cfg.optimizer,
        "test_cfg": cfg.test,
        "train_cfg": cfg.train,
        "encoder": encoder,
        "encoder_visualizer": visualizer,
        "decoder": get_decoder(cfg.model.decoder, cfg.dataset),
        "losses": get_losses(cfg.loss),
        "step_tracker": StepTracker(),
    }
    model = ModelWrapper.load_from_checkpoint(
        checkpoint, map_location="cpu", strict=True, **kwargs
    )
    model.eval().to(device)
    return model


def aggregate(cases: list[dict]) -> dict:
    grouped = defaultdict(list)
    for case in cases:
        for region in ("full", "object", "background"):
            for metric, value in case[region].items():
                if metric != "pixels" and math.isfinite(value):
                    grouped[f"{region}_{metric}"].append(value)
    return {key: float(np.mean(values)) for key, values in sorted(grouped.items())}


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.empty(1, device=device)
    protocol = load_uco3d_protocol(args.protocol_dir)
    if args.selection == "protocol_prefix":
        selected = {
            "train": protocol["train_scenes"][: args.train_scenes],
            "validation": protocol["validation_scenes"][: args.validation_scenes],
        }
    elif args.selection == "balanced_prefix":
        selected = {
            "train": balanced_prefix_records(protocol["train_scenes"], args.train_scenes),
            "validation": balanced_prefix_records(
                protocol["validation_scenes"], args.validation_scenes
            ),
        }
    else:
        selected = {
            "train": representative_records(protocol["train_scenes"], args.train_scenes),
            "validation": representative_records(
                protocol["validation_scenes"], args.validation_scenes
            ),
        }
    torch.manual_seed(20261107)
    torch.cuda.reset_peak_memory_stats(device)
    model = load_model(args.mvsplat_root, args.checkpoint, device)
    perceptual = lpips.LPIPS(net="alex", spatial=True).eval().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    cases = []
    encoder_times = []
    decoder_times = []

    with torch.inference_mode():
        for split, records in selected.items():
            for scene_index, record in enumerate(records):
                adapter = UCO3DRealKAdapter(
                    args.uco3d_root, [record], image_size=args.source_size
                )
                step = scene_index if split == "train" else 300000 + scene_index
                sample = adapter.load_sample(
                    record,
                    step=step,
                    condition_count=2,
                    target_count=args.target_views,
                    policy="distributed",
                )
                context = view_batch(
                    sample["input"], sample["condition_views"], args.native_size, device
                )
                target = view_batch(
                    sample["target_gt"], sample["target_views"], args.native_size, device
                )
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                gaussians = model.encoder(
                    context,
                    global_step=300000,
                    deterministic=True,
                    scene_names=[sample["scene"]],
                )
                torch.cuda.synchronize(device)
                encoder_times.append(time.perf_counter() - started)
                started = time.perf_counter()
                output = model.decoder.forward(
                    gaussians,
                    target["extrinsics"],
                    target["intrinsics"],
                    target["near"],
                    target["far"],
                    (args.native_size, args.native_size),
                    depth_mode=None,
                )
                torch.cuda.synchronize(device)
                decoder_times.append(time.perf_counter() - started)
                predictions = output.color[0].clamp(0, 1)
                targets = target["image"][0]
                valid_masks = F.interpolate(
                    sample["target_valid"][:, None].float(),
                    (args.native_size, args.native_size),
                    mode="nearest",
                )[:, 0].bool()
                object_masks = F.interpolate(
                    sample["target_mask"][:, None].float(),
                    (args.native_size, args.native_size),
                    mode="nearest",
                )[:, 0] >= 0.5
                object_masks &= valid_masks
                dilated_objects = F.max_pool2d(
                    object_masks[:, None].float(), 9, stride=1, padding=4
                )[:, 0].bool()
                background_masks = valid_masks & ~dilated_objects

                lpips_maps = perceptual(predictions * 2 - 1, targets * 2 - 1)
                lpips_maps = F.interpolate(
                    lpips_maps,
                    (args.native_size, args.native_size),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                for target_index, view in enumerate(sample["target_views"]):
                    prediction_np = predictions[target_index].permute(1, 2, 0).cpu().numpy()
                    target_np = targets[target_index].permute(1, 2, 0).cpu().numpy()
                    valid_np = valid_masks[target_index].cpu().numpy()
                    object_np = object_masks[target_index].cpu().numpy()
                    background_np = background_masks[target_index].cpu().numpy()
                    _, ssim_full = structural_similarity(
                        target_np,
                        prediction_np,
                        channel_axis=2,
                        data_range=1.0,
                        full=True,
                    )
                    ssim_map = (
                        ssim_full.mean(axis=2) if ssim_full.ndim == 3 else ssim_full
                    )
                    lpips_map = lpips_maps[target_index].cpu().numpy()
                    case = {
                        "split": split,
                        "scene": sample["scene"],
                        "category": record["category"],
                        "frame_number": int(view["frame_number"]),
                        "condition_frames": [
                            int(item["frame_number"])
                            for item in sample["condition_views"]
                        ],
                        "full": region_metrics(
                            prediction_np, target_np, valid_np, ssim_map, lpips_map
                        ),
                        "object": region_metrics(
                            prediction_np, target_np, object_np, ssim_map, lpips_map
                        ),
                        "background": region_metrics(
                            prediction_np,
                            target_np,
                            background_np,
                            ssim_map,
                            lpips_map,
                        ),
                    }
                    cases.append(case)
                    save_panel(
                        args.output
                        / "comparisons"
                        / f"{split}_{sample['scene']}_{view['frame_number']}.png",
                        target_np,
                        prediction_np,
                        valid_np,
                        sample["scene"],
                        int(view["frame_number"]),
                    )

    repo_commit = subprocess.check_output(
        ["git", "-C", str(args.mvsplat_root), "rev-parse", "HEAD"], text=True
    ).strip()
    summary = {
        "evaluation": "mvsplat_uco3d_internal_smoke_v1",
        "internal_only": True,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "config_frozen_for_blind": False,
        "method": "official MVSplat RealEstate10K checkpoint",
        "official_repository": "https://github.com/donydchen/mvsplat",
        "repository_commit": repo_commit,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "k": 2,
        "target_views_per_scene": args.target_views,
        "source_canvas": [args.source_size, args.source_size],
        "native_resolution": [args.native_size, args.native_size],
        "valid_canvas": "nearest-resized frame.mask_crop; padding excluded from every metric",
        "camera_contract": "uCO3D OpenCV W2C inverted to MVSplat OpenCV C2W; full-canvas normalized K",
        "depth_range": {"near": 1.0, "far": 100.0, "source": "official re10k config"},
        "condition_policy": "distributed",
        "scene_selection": args.selection,
        "parameter_count": parameter_count,
        "peak_gpu_memory_gib": float(torch.cuda.max_memory_allocated(device) / 2**30),
        "mean_encoder_seconds_per_scene": float(np.mean(encoder_times)),
        "mean_decoder_seconds_per_scene": float(np.mean(decoder_times)),
        "mean_decoder_seconds_per_target": float(
            np.mean(decoder_times) / args.target_views
        ),
        "hole_rate": None,
        "hole_rate_note": "The official decoder exposes RGB/depth but not accumulated alpha; black_rate is reported without inventing an alpha-hole metric.",
        "selected_scenes": {
            split: [record["sequence_name"] for record in records]
            for split, records in selected.items()
        },
        "aggregate": aggregate(cases),
        "cases": cases,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not cases or not all(
        math.isfinite(value)
        for value in summary["aggregate"].values()
    ):
        raise SystemExit("Non-finite or empty MVSplat internal smoke result")


if __name__ == "__main__":
    main()
