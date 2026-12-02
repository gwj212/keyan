"""Local VGGT reconstruction utilities extracted from the old bridge."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

VGGT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VGGT_MODEL = (
    VGGT_ROOT / "ckpts/models--facebook--VGGT-1B/snapshots"
    / "860abec7937da0a4c03c41d3c269c366e82abdf9"
)
DEFAULT_CHECKPOINT = VGGT_ROOT / "ckpts/ckpt.pth"


def write_pointcloud_ply(
    path: Path, xyz: np.ndarray, color: np.ndarray, opacity: np.ndarray
) -> None:
    """Write a compact binary PLY containing Gaussian centers as colored points."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.empty(
        len(xyz),
        dtype=[
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1"),
        ],
    )
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    rgb = (np.clip(color, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    vertices["alpha"] = (np.clip(opacity.reshape(-1), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar alpha\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as handle:
        handle.write(header)
        vertices.tofile(handle)


def gaussian_statistics(
    gaussians: dict[str, Any],
    opacity_threshold: float,
    max_points: int,
    seed: int,
    pointcloud_path: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    xyz = gaussians["xyz"].detach().float().cpu().numpy().reshape(-1, 3)
    color = gaussians["color"].detach().float().cpu().numpy().reshape(-1, 3)
    opacity = gaussians["opacity"].detach().float().cpu().numpy().reshape(-1, 1)
    scale = gaussians["scale"].detach().float().cpu().numpy().reshape(-1, 3)
    finite = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(color).all(axis=1)
        & np.isfinite(opacity).all(axis=1)
        & np.isfinite(scale).all(axis=1)
    )
    keep = finite & (opacity[:, 0] >= opacity_threshold)
    kept_indices = np.flatnonzero(keep)
    above_threshold = int(len(kept_indices))
    if max_points > 0 and len(kept_indices) > max_points:
        rng = np.random.default_rng(seed)
        kept_indices = np.sort(rng.choice(kept_indices, max_points, replace=False))
    if not len(kept_indices):
        raise RuntimeError(
            f"No finite Gaussians remain at opacity threshold {opacity_threshold}"
        )
    exported_xyz = xyz[kept_indices]
    write_pointcloud_ply(
        pointcloud_path, exported_xyz, color[kept_indices], opacity[kept_indices]
    )
    bbox_min = exported_xyz.min(axis=0)
    bbox_max = exported_xyz.max(axis=0)
    finite_opacity = opacity[finite, 0]
    finite_scale = scale[finite]
    metrics = {
        "raw_gaussians": int(len(xyz)),
        "finite_gaussians": int(finite.sum()),
        "above_opacity_threshold": above_threshold,
        "exported_points": int(len(kept_indices)),
        "opacity_threshold": float(opacity_threshold),
        "opacity": {
            "mean": float(finite_opacity.mean()),
            "p50": float(np.quantile(finite_opacity, 0.5)),
            "p90": float(np.quantile(finite_opacity, 0.9)),
            "max": float(finite_opacity.max()),
        },
        "scale": {
            "mean": [float(value) for value in finite_scale.mean(axis=0)],
            "p50": [float(value) for value in np.quantile(finite_scale, 0.5, axis=0)],
        },
        "bbox_min": [float(value) for value in bbox_min],
        "bbox_max": [float(value) for value in bbox_max],
        "bbox_diagonal": float(np.linalg.norm(bbox_max - bbox_min)),
        "point_cloud": str(pointcloud_path),
    }
    return metrics, exported_xyz


def cpu_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def resize_vggt_images(images: torch.Tensor, max_side: int) -> torch.Tensor:
    height, width = images.shape[-2:]
    if max_side <= 0 or max(height, width) <= max_side:
        return images
    scale = max_side / max(height, width)
    target_height = max(14, int(round(height * scale / 14)) * 14)
    target_width = max(14, int(round(width * scale / 14)) * 14)
    return torch.nn.functional.interpolate(
        images,
        size=(target_height, target_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def load_reconstruction_checkpoint(model: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    state = torch.load(checkpoint, map_location="cpu")
    missing, unexpected = model.gaussian_head.load_state_dict(
        state["gaussian_head_state_dict"], strict=False
    )
    if "dpt_feature_head_state_dict" in state:
        model.dpt_feature_head.load_state_dict(
            state["dpt_feature_head_state_dict"], strict=False
        )
    print(
        f"VGGT checkpoint step={state.get('global_step')} "
        f"gaussian_missing={len(missing)} gaussian_unexpected={len(unexpected)}"
    )
    return {
        "global_step": state.get("global_step"),
        "epoch": state.get("epoch"),
        "metrics": state.get("metrics"),
    }


def reconstruct_branch(
    model: torch.nn.Module,
    image_paths: list[str],
    branch_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    max_side: int,
    opacity_threshold: float,
    max_points: int,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    from vggt.utils.load_fn import load_and_preprocess_images

    branch_started = time.perf_counter()
    preprocess_started = time.perf_counter()
    reconstruction_input = load_and_preprocess_images(image_paths, mode="pad")
    reconstruction_input = resize_vggt_images(reconstruction_input, max_side).to(device)
    preprocess_seconds = time.perf_counter() - preprocess_started
    inference_started = time.perf_counter()
    with torch.inference_mode(), torch.cuda.amp.autocast(dtype=dtype):
        reconstruction = model(reconstruction_input.unsqueeze(0))
    torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    export_started = time.perf_counter()
    torch.save(cpu_tree(reconstruction), branch_dir / "vggt_reconstruction.pt")
    reconstruction_metrics, exported_xyz = gaussian_statistics(
        reconstruction["gaussians"],
        opacity_threshold,
        max_points,
        seed,
        branch_dir / "point_cloud.ply",
    )
    export_seconds = time.perf_counter() - export_started
    reconstruction_metrics.update(
        {
            "input_count": len(image_paths),
            "input_shape": list(reconstruction_input.shape),
            "output_keys": list(reconstruction),
            "elapsed_seconds": time.perf_counter() - branch_started,
            "timing_seconds": {
                "input_preprocess": preprocess_seconds,
                "model_inference": inference_seconds,
                "serialize_and_export": export_seconds,
            },
        }
    )
    del reconstruction, reconstruction_input
    torch.cuda.empty_cache()
    return reconstruction_metrics, exported_xyz
