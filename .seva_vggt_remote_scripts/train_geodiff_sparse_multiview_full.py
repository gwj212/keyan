#!/usr/bin/env python3
"""Full-data sparse-multiview training for the MVGen--GeoDiff--VGGT model.

The script is deliberately independent from ``/root/vggt/train_nogt.py``.
It starts from the accepted Stage-2A and BiCAVO checkpoints, runs frozen
MVGenMaster online with 1--4 real condition views, and supervises only real
views that were *not* used as conditions.  No external test directory is
opened.  The first phase trains only the existing BiCAVO visibility MLP and a
small source/provenance gate; all MVGen and VGGT weights stay frozen.

Because the host has insufficient free disk for a 7.8k-scene feature cache,
MVGen images/features live only for one optimization step.  Checkpoints and a
JSONL trace are the only persistent outputs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path("/root/seva_vggt")
MVGEN = ROOT / "candidates/MVGenMaster"
VGGT_ROOT = Path("/root/vggt")
MVGEN_SITE = ROOT / "candidates/env_mvgen/lib/python3.10/site-packages"
sys.path[:0] = [str(VGGT_ROOT), str(ROOT / "bridge"), str(MVGEN)]
# The main SEVA environment owns torch/gsplat.  Append (do not prepend) the
# MVGen environment only for pure-Python packages absent from that environment.
if MVGEN_SITE.is_dir():
    sys.path.append(str(MVGEN_SITE))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from easydict import EasyDict
from omegaconf import OmegaConf
from PIL import Image, ImageOps
from torchvision.transforms import Compose, Normalize, ToTensor

import run_pipeline as rp
from cache_mvgen_multiscale_features import MultiScaleCollector
from train_cavo_c1 import render_objective
from train_geodiff_vggt_stage1 import (
    GeoDiffBridge,
    MODEL_CANVAS,
    PATCH_SIZE,
    depth_metrics,
    normalized_log_depth,
    run_model,
    scene_gaussians,
)
from vggt.models.vggt import VGGT
from vggt.utils.gs_optimizer import ssim
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol", type=Path,
        default=ROOT / "config/geodiff_sparse_full/protocol.json",
    )
    parser.add_argument(
        "--stage2a-checkpoint", type=Path,
        default=ROOT / "outputs/geodiff_vggt_300/stage2a_full_v4/best.pt",
    )
    parser.add_argument(
        "--bicavo-checkpoint", type=Path,
        default=ROOT / "outputs/geodiff_vggt_300/c15_bicavo_mid_40_v1/final.pt",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs/geodiff_sparse_full/stage3_source_visibility_v1",
    )
    parser.add_argument(
        "--base-model", type=Path,
        default=MVGEN / "check_points/sd2-community-stable-diffusion-2-1",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-scenes", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--condition-probs", default="0.20,0.30,0.30,0.20")
    parser.add_argument("--max-view-mapping-cost", type=float, default=1.5)
    parser.add_argument("--targets-per-step", type=int, default=2)
    parser.add_argument("--mvgen-steps", type=int, default=12)
    parser.add_argument("--mvgen-cfg", type=float, default=2.0)
    parser.add_argument("--render-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--freeze-visibility", action="store_true")
    parser.add_argument("--source-bias-limit", type=float, default=0.25)
    parser.add_argument("--source-bias-min-conditions", type=int, default=1)
    parser.add_argument("--weight-bias-trust", type=float, default=0.0)
    parser.add_argument("--bias-trust-radius", type=float, default=0.003)
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--weight-render", type=float, default=1.0)
    parser.add_argument("--weight-object", type=float, default=0.05)
    parser.add_argument("--weight-cavo", type=float, default=0.05)
    parser.add_argument("--weight-scale", type=float, default=0.10)
    parser.add_argument("--weight-depth", type=float, default=0.05)
    parser.add_argument("--beta-fg", type=float, default=math.log(4.0))
    parser.add_argument("--beta-bg", type=float, default=math.log(2.0))
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--paired-source-validation", action="store_true")
    parser.add_argument("--max-validation-scenes", type=int, default=28)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def pad_w2c(value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape == (4, 4):
        return array
    result = np.eye(4, dtype=np.float32)
    result[:3, :4] = array
    return result


def camera_directions(views: list[dict]) -> np.ndarray:
    w2c = np.stack([pad_w2c(view["extrinsic"]) for view in views])
    centres = np.linalg.inv(w2c)[:, :3, 3]
    centre = np.median(centres, axis=0, keepdims=True)
    directions = centres - centre
    norm = np.linalg.norm(directions, axis=1, keepdims=True)
    weak = norm[:, 0] < 1e-6
    if weak.any():
        directions[weak] = centres[weak]
        norm = np.linalg.norm(directions, axis=1, keepdims=True)
    return directions / np.clip(norm, 1e-6, None)


def angular_distance(directions: np.ndarray) -> np.ndarray:
    cosine = np.clip(directions @ directions.T, -1.0, 1.0)
    return np.arccos(cosine) / math.pi


def farthest_subset(distance: np.ndarray, count: int, start: int) -> list[int]:
    chosen = [int(start)]
    while len(chosen) < count:
        nearest = distance[:, chosen].min(axis=1)
        nearest[chosen] = -1
        chosen.append(int(nearest.argmax()))
    return chosen


def choose_condition_count(rng: random.Random, probabilities: list[float]) -> int:
    value = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities, 1):
        cumulative += probability
        if value <= cumulative:
            return index
    return 4


def load_scene_views(record: dict, protocol: dict) -> list[dict]:
    scene = record["scene"]
    renamed_root = Path(protocol["train_root"]) / scene
    completion_root = Path(protocol["completion_root"]) / scene
    cameras = json.loads((completion_root / "cameras.json").read_text())
    views = []
    mapping_costs = record.get("mapping_costs", [0.0] * len(record["renamed_view_indices"]))
    for renamed, original, mapping_cost in zip(
        record["renamed_view_indices"], record["completion_original_indices"], mapping_costs
    ):
        key = f"{int(original):02d}"
        camera = cameras[key]
        views.append(
            {
                "renamed_index": int(renamed),
                "original_index": int(original),
                "mapping_cost": float(mapping_cost),
                "image": str(renamed_root / f"{int(renamed):02d}.jpg"),
                "mask": str(completion_root / "masks" / f"{key}.png"),
                "extrinsic": camera["extrinsic"],
                "intrinsic": camera["intrinsic"],
                "height": int(camera["height"]),
                "width": int(camera["width"]),
            }
        )
    return views


def sample_sparse_views(
    record: dict, protocol: dict, epoch: int, global_step: int, probabilities: list[float],
    max_view_mapping_cost: float,
) -> tuple[list[dict], int, str, torch.Tensor]:
    views = load_scene_views(record, protocol)
    eligible = [view for view in views if view["mapping_cost"] <= max_view_mapping_cost]
    if len(eligible) < 8:
        eligible = sorted(views, key=lambda view: view["mapping_cost"])[:8]
    views = eligible
    directions = camera_directions(views)
    distance = angular_distance(directions)
    rng = random.Random(f"{record['scene']}:{epoch}:{global_step}:{protocol['seed']}")
    selected = farthest_subset(distance, 8, rng.randrange(len(views)))
    condition_count = choose_condition_count(rng, probabilities)
    policy = "distributed" if rng.random() < 0.5 else "clustered"
    seed = rng.choice(selected)
    if policy == "distributed":
        local_distance = distance[np.ix_(selected, selected)]
        local = farthest_subset(local_distance, condition_count, selected.index(seed))
        conditions = [selected[index] for index in local]
    else:
        conditions = sorted(selected, key=lambda index: distance[seed, index])[:condition_count]
    targets = [index for index in selected if index not in conditions]
    ordered_indices = conditions + targets
    ordered = [views[index] for index in ordered_indices]
    cond_local = list(range(condition_count))
    ordered_directions = directions[ordered_indices]
    ordered_distance = angular_distance(ordered_directions)
    nearest_condition = ordered_distance[:, cond_local].min(axis=1)
    mean_condition = ordered_distance[:, cond_local].mean(axis=1)
    source_meta = torch.tensor(
        [
            [
                1.0 if slot < condition_count else 0.0,
                condition_count / 4.0,
                float(nearest_condition[slot]),
                float(mean_condition[slot]),
            ]
            for slot in range(8)
        ],
        dtype=torch.float32,
    )
    return ordered, condition_count, policy, source_meta


def valid_canvas_mask(views: list[dict]) -> torch.Tensor:
    valid = torch.zeros((len(views), MODEL_CANVAS, MODEL_CANVAS), dtype=torch.bool)
    for index, view in enumerate(views):
        width, height = int(view["width"]), int(view["height"])
        if width >= height:
            resized_width = MODEL_CANVAS
            resized_height = round(height * MODEL_CANVAS / width / PATCH_SIZE) * PATCH_SIZE
        else:
            resized_height = MODEL_CANVAS
            resized_width = round(width * MODEL_CANVAS / height / PATCH_SIZE) * PATCH_SIZE
        x0 = (MODEL_CANVAS - resized_width) // 2
        y0 = (MODEL_CANVAS - resized_height) // 2
        valid[index, y0 : y0 + resized_height, x0 : x0 + resized_width] = True
    return valid


def object_masks(views: list[dict]) -> torch.Tensor:
    masks = []
    for view in views:
        image = Image.open(view["mask"]).convert("L")
        width, height = image.size
        if width >= height:
            resized_width = MODEL_CANVAS
            resized_height = round(height * MODEL_CANVAS / width / PATCH_SIZE) * PATCH_SIZE
        else:
            resized_height = MODEL_CANVAS
            resized_width = round(width * MODEL_CANVAS / height / PATCH_SIZE) * PATCH_SIZE
        image = image.resize((resized_width, resized_height), Image.Resampling.NEAREST)
        canvas = np.zeros((MODEL_CANVAS, MODEL_CANVAS), dtype=np.bool_)
        x0 = (MODEL_CANVAS - resized_width) // 2
        y0 = (MODEL_CANVAS - resized_height) // 2
        canvas[y0 : y0 + resized_height, x0 : x0 + resized_width] = np.asarray(image) > 127
        masks.append(torch.from_numpy(canvas))
    return torch.stack(masks)


class SourceAwareBiCAVOBridge(GeoDiffBridge):
    """BiCAVO with a zero-initialized view-provenance residual."""

    def __init__(
        self, channels: dict[str, int], beta_fg: float, beta_bg: float,
        source_bias_limit: float = 0.25, source_bias_min_conditions: int = 1,
    ):
        super().__init__(channels)
        self.beta_fg = float(beta_fg)
        self.beta_bg = float(beta_bg)
        self.source_bias_limit = float(source_bias_limit)
        self.source_bias_min_conditions = int(source_bias_min_conditions)
        self.source_encoder = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.source_encoder[-1].weight)
        nn.init.zeros_(self.source_encoder[-1].bias)
        self.current_source_meta: torch.Tensor | None = None
        self.last_log_scale: torch.Tensor | None = None
        self.last_source_bias: torch.Tensor | None = None

    def hook(self, module, inputs, output):
        result = super().hook(module, inputs, output)
        if self.current_source_meta is None or self.visibility_logits is None:
            raise RuntimeError("source metadata must be set before the VGGT forward")
        metadata = self.current_source_meta.to(self.visibility_logits.device)
        if metadata.shape[0] != self.visibility_logits.shape[1]:
            raise ValueError(
                f"source metadata/view mismatch: {tuple(metadata.shape)} vs "
                f"{tuple(self.visibility_logits.shape)}"
            )
        raw_bias = self.source_encoder(metadata.float()).view(1, metadata.shape[0], 1)
        # Provenance correction is intentionally a bounded residual and only
        # applies to generated evidence.  Real condition views keep the
        # audited BiCAVO visibility map exactly unchanged.
        generated = (1.0 - metadata[:, 0]).view(1, metadata.shape[0], 1)
        # The source residual is only trusted once enough real observations
        # constrain the generated evidence.  K is stored as metadata[:, 1] / 4.
        condition_count = metadata[:, 1] * 4.0
        active = (
            condition_count >= float(self.source_bias_min_conditions) - 0.5
        ).to(raw_bias.dtype).view(1, metadata.shape[0], 1)
        source_bias = self.source_bias_limit * torch.tanh(raw_bias) * generated * active
        self.visibility_logits = self.visibility_logits + source_bias
        self.last_source_bias = source_bias
        return result

    def apply_visibility(self, prediction: dict) -> torch.Tensor:
        if self.visibility_logits is None:
            raise RuntimeError("visibility logits were not produced")
        opacity = prediction["gaussians"]["opacity"].float().clamp(1e-6, 1 - 1e-6)
        b, s, n, channels = opacity.shape
        side_out = int(round(math.sqrt(n)))
        p = self.visibility_logits.shape[-1]
        side = int(round(math.sqrt(p)))
        if side_out * side_out != n or side * side != p or channels != 1:
            raise ValueError(f"bad visibility/opacity shapes: {p=} {tuple(opacity.shape)}")
        direction = torch.tanh(self.visibility_logits.float())
        log_scale = torch.where(
            direction >= 0, self.beta_fg * direction, self.beta_bg * direction
        )
        log_scale = F.interpolate(
            log_scale.reshape(b * s, 1, side, side),
            (side_out, side_out), mode="bilinear", align_corners=False,
        ).reshape(b, s, n, 1)
        optical_depth = -torch.log1p(-opacity)
        adjusted = 1.0 - torch.exp(-optical_depth * torch.exp(log_scale))
        prediction["gaussians"]["opacity"] = adjusted.to(
            prediction["gaussians"]["opacity"].dtype
        )
        self.last_log_scale = log_scale
        return torch.exp(log_scale)


class OnlineMVGen:
    def __init__(self, base_model: Path, steps: int, cfg: float, seed: int):
        # DepthPro's bundled config resolves its checkpoint relative to the
        # MVGen repository (``./check_points/depth_pro.pt``).
        os.chdir(MVGEN)
        from depth_pro.depth_pro import create_model_and_transforms
        from my_diffusers.models import UNet2DConditionModel
        from my_diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_multiview import (
            StableDiffusionMultiViewPipeline,
        )
        from src.modules.schedulers import get_diffusion_scheduler

        self.steps = int(steps)
        self.cfg = float(cfg)
        self.seed = int(seed)
        self.model_dir = MVGEN / "check_points/pretrained_model"
        self.config = EasyDict(OmegaConf.load(self.model_dir / "config.yaml"))
        self.config.pretrained_model_name_or_path = str(base_model.resolve())
        self.config.nframe = 8
        self.depth_model, self.depth_transform = create_model_and_transforms(
            device=torch.device("cuda")
        )
        self.depth_model.eval()
        vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", local_files_only=True)
        unet = UNet2DConditionModel.from_pretrained(
            base_model,
            subfolder="unet",
            rank=0,
            model_cfg=self.config.model_cfg,
            low_cpu_mem_usage=False,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        )
        unet.load_state_dict(torch.load(self.model_dir / "ema_unet.pt", map_location="cpu"))
        vae.requires_grad_(False).to("cuda", dtype=torch.float16)
        unet.requires_grad_(False).eval().to("cuda", dtype=torch.float16)
        self.collector = MultiScaleCollector(unet, 8)
        self.pipeline = StableDiffusionMultiViewPipeline.from_pretrained(
            base_model,
            vae=vae,
            unet=unet,
            scheduler=get_diffusion_scheduler(self.config, name="DDIM"),
            safety_checker=None,
            torch_dtype=torch.float16,
            local_files_only=True,
        ).to("cuda")

    def choose_hw(self, height: int, width: int) -> tuple[int, int]:
        ratios = json.loads((self.model_dir / "ratio_set.json").read_text())
        return min(
            (tuple(value) for value in ratios),
            key=lambda value: abs(value[0] / value[1] - height / width),
        )

    def infer_depth(self, view: dict) -> tuple[np.ndarray, float]:
        from depth_pro.utils import load_rgb

        rgb, _, _ = load_rgb(view["image"])
        tensor = self.depth_transform(rgb)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            depth = self.depth_model.infer(
                tensor,
                f_px=torch.tensor(float(view["intrinsic"][0][0]), device="cuda"),
            )["depth"].float().cpu().numpy()
        mask = np.asarray(Image.open(view["mask"]).convert("L")) > 127
        if mask.shape != depth.shape:
            mask = cv2.resize(
                mask.astype(np.uint8), (depth.shape[1], depth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        valid = mask & np.isfinite(depth) & (depth > 0)
        if valid.sum() < 100:
            valid = np.isfinite(depth) & (depth > 0)
        return depth, float(np.median(depth[valid]))

    def generate(self, views: list[dict], condition_count: int, temp_root: Path) -> dict:
        w2cs = np.stack([pad_w2c(view["extrinsic"]) for view in views])
        c2ws = np.linalg.inv(w2cs)
        radii = [float(np.linalg.norm(c2ws[index, :3, 3])) for index in range(condition_count)]
        raw_depths, scales = [], []
        for index in range(condition_count):
            depth, median = self.infer_depth(views[index])
            raw_depths.append(depth)
            scales.append(radii[index] / max(median, 1e-6))
        common_scale = float(np.median(scales))
        positions = c2ws[:, :3, 3]
        extent = float(np.max(positions.max(0) - positions.min(0)))
        pose_scale = (
            float(self.config.camera_longest_side / extent)
            if extent > self.config.camera_longest_side else 1.0
        )
        w2cs[:, :3, 3] *= pose_scale
        first = ImageOps.exif_transpose(Image.open(views[0]["image"])).convert("RGB")
        height, width = self.choose_hw(first.height, first.width)
        transform = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)])
        image_tensors, depth_tensors, real_resized = [], [], []
        for index in range(condition_count):
            source = ImageOps.exif_transpose(Image.open(views[index]["image"])).convert("RGB")
            source = source.resize(
                (width, height),
                Image.Resampling.LANCZOS if height < source.height else Image.Resampling.BICUBIC,
            )
            real_resized.append(source)
            image_tensors.append(transform(source))
            depth = raw_depths[index] * common_scale * pose_scale
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
            depth_tensors.append(torch.from_numpy(depth)[None])
        intrinsics = []
        for view in views:
            intrinsic = np.asarray(view["intrinsic"], dtype=np.float32).copy()
            intrinsic[0] *= width / view["width"]
            intrinsic[1] *= height / view["height"]
            intrinsics.append(intrinsic)
        generated_count = 8 - condition_count
        images = torch.cat(
            [
                torch.stack(image_tensors),
                torch.zeros((generated_count, 3, height, width), dtype=torch.float32),
            ]
        ).cuda()
        depths = torch.cat(
            [
                torch.stack(depth_tensors),
                torch.zeros((generated_count, 1, height, width), dtype=torch.float32),
            ]
        ).cuda()
        local_config = copy.deepcopy(self.config)
        local_config.save_path = str(temp_root)
        self.collector.latest.clear()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            result = self.pipeline(
                images=images,
                nframe=8,
                cond_num=condition_count,
                key_rescale=1.2,
                height=height,
                width=width,
                intrinsics=torch.from_numpy(np.stack(intrinsics)).cuda(),
                extrinsics=torch.from_numpy(w2cs).cuda(),
                num_inference_steps=self.steps,
                guidance_scale=self.cfg,
                output_type="np",
                config=local_config,
                tag=["custom"] * 8,
                class_label=0,
                depth=depths,
                vae=self.pipeline.vae,
                generator=torch.Generator(device="cpu").manual_seed(self.seed),
            ).images
        features = {key: value.clone() for key, value in self.collector.latest.items()}
        if set(features) != {"scale_1_8", "scale_1_16", "scale_1_32"}:
            raise RuntimeError(f"incomplete MVGen features: {sorted(features)}")
        input_dir = temp_root / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        input_paths = []
        for index in range(8):
            path = input_dir / f"{index:02d}.png"
            if index < condition_count:
                real_resized[index].save(path)
            else:
                array = (np.clip(result[index], 0, 1) * 255 + 0.5).astype(np.uint8)
                Image.fromarray(array).save(path)
            input_paths.append(str(path))
        input_tensor = load_and_preprocess_images(input_paths, mode="pad")
        del images, depths, result
        torch.cuda.empty_cache()
        return {"input": input_tensor, "features": features, "height": height, "width": width}


def compute_teacher_depth(model: nn.Module, gt: torch.Tensor, device: torch.device, dtype) -> torch.Tensor:
    camera, dpt, gaussian = model.camera_head, model.dpt_feature_head, model.gaussian_head
    model.camera_head = None
    model.dpt_feature_head = None
    model.gaussian_head = None
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            prediction = model(gt[None].to(device))
        depth = prediction["depth"][0].detach()
        del prediction
    finally:
        model.camera_head, model.dpt_feature_head, model.gaussian_head = camera, dpt, gaussian
    return depth


def scale_supervision(bridge: SourceAwareBiCAVOBridge, sample: dict, device: torch.device):
    log_scale = bridge.last_log_scale
    if log_scale is None:
        raise RuntimeError("missing BiCAVO log scale")
    _, s, n, _ = log_scale.shape
    side = int(round(math.sqrt(n)))
    foreground = F.interpolate(
        sample["object_mask"][:, None].float().to(device),
        (side, side), mode="nearest",
    ).reshape(1, s, n, 1) > 0.5
    valid = F.interpolate(
        sample["valid"][:, None].float().to(device),
        (side, side), mode="nearest",
    ).reshape(1, s, n, 1) > 0.5
    background = valid & ~foreground
    fg_loss = (
        F.smooth_l1_loss(
            log_scale[foreground], torch.full_like(log_scale[foreground], bridge.beta_fg), beta=0.1,
        ) if bool(foreground.any()) else log_scale.sum() * 0.0
    )
    bg_loss = (
        F.smooth_l1_loss(
            log_scale[background], torch.zeros_like(log_scale[background]), beta=0.1,
        ) if bool(background.any()) else log_scale.sum() * 0.0
    )
    return 0.5 * (fg_loss + bg_loss), fg_loss, bg_loss


def save_checkpoint(
    path: Path, bridge: SourceAwareBiCAVOBridge, optimizer, epoch: int,
    next_index: int, global_step: int, args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "stage": "sparse_multiview_source_visibility",
            "bridge": bridge.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "next_index": next_index,
            "global_step": global_step,
            "fixed_route_parameters": {
                "route_alpha_l1": 0.54,
                "local_route_margin": -0.013,
                "local_fg_boost": 4.0,
            },
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "test_split_accessed": False,
        },
        path,
    )


def balanced_validation_records(records: list[dict], limit: int) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    selected = []
    round_index = 0
    categories = sorted(groups)
    while len(selected) < limit:
        added = False
        for category in categories:
            if round_index < len(groups[category]) and len(selected) < limit:
                selected.append(groups[category][round_index])
                added = True
        if not added:
            break
        round_index += 1
    return selected


def validate(
    model, bridge, generator, protocol: dict, records: list[dict], args,
    probabilities: list[float], device: torch.device, dtype,
) -> dict:
    rows = []
    bridge.eval()
    model.eval()
    for index, record in enumerate(records):
        # Cycle K=1..4 exactly, so validation does not inherit sampling noise.
        condition_count = 1 + index % 4
        fixed_probabilities = [1.0 if k == condition_count else 0.0 for k in range(1, 5)]
        views, actual_count, policy, source_meta = sample_sparse_views(
            record, protocol, 0, index, fixed_probabilities, args.max_view_mapping_cost
        )
        with tempfile.TemporaryDirectory(prefix="sparse_val_", dir=str(args.output)) as temporary:
            generated = generator.generate(views, actual_count, Path(temporary))
            gt = load_and_preprocess_images([view["image"] for view in views], mode="pad")
            sample = {
                "scene": record["scene"],
                "input": generated["input"],
                "gt": gt,
                "features": generated["features"],
                "valid": valid_canvas_mask(
                    [dict(view, height=generated["height"], width=generated["width"]) for view in views]
                ),
                "object_mask": object_masks(views),
            }
        teacher_depth = compute_teacher_depth(model, sample["gt"], device, dtype)
        bridge.current_source_meta = source_meta
        with torch.inference_mode():
            prediction, density_scale = run_model(model, bridge, sample, device, dtype, True)
            targets = list(range(actual_count, 8))
            objectives = render_objective(
                prediction, sample["gt"].to(device), sample["object_mask"], sample["valid"],
                targets, pose_encoding_to_extri_intri, ssim, args.render_size,
                scene_gaussians, True,
            )
            predicted_depth = prediction["depth"][0].float()
            for row in objectives["rows"]:
                row.update(depth_metrics(predicted_depth[row["slot"]], teacher_depth[row["slot"]]))
                row.update(
                    {
                        "scene": record["scene"],
                        "condition_count": actual_count,
                        "condition_policy": policy,
                        "condition_views": [view["renamed_index"] for view in views[:actual_count]],
                        "target_view": views[row["slot"]]["renamed_index"],
                    }
                )
                rows.append(row)
        print(f"VAL {index + 1}/{len(records)} {record['scene']} K={actual_count}", flush=True)
        del prediction, density_scale, teacher_depth, sample
        torch.cuda.empty_cache()
    keys = (
        "psnr", "ssim", "l1", "object_psnr", "object_l1", "empty_view",
        "depth_absrel", "depth_bad20", "depth_silog",
    )
    metrics = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None and math.isfinite(float(row[key]))]
        metrics[key] = float(np.mean(values)) if values else None
    metrics["views"] = len(rows)
    metrics["scenes"] = len(records)
    return {"metrics": metrics, "rows": rows, "test_split_accessed": False}


def summarize_validation_rows(rows: list[dict], scene_count: int) -> dict:
    keys = (
        "psnr", "ssim", "l1", "object_psnr", "object_l1", "empty_view",
        "depth_absrel", "depth_bad20", "depth_silog",
    )
    metrics = {}
    for key in keys:
        values = [
            float(row[key]) for row in rows
            if row.get(key) is not None and math.isfinite(float(row[key]))
        ]
        metrics[key] = float(np.mean(values)) if values else None
    metrics["views"] = len(rows)
    metrics["scenes"] = scene_count
    return metrics


def validate_paired_source(
    model, bridge, generator, protocol: dict, records: list[dict], args,
    probabilities: list[float], device: torch.device, dtype,
) -> dict:
    """Compare source residual against identity on exactly the same prediction.

    MVGen is stochastic across independent processes even with the same nominal
    seed on this stack.  This evaluator generates each sample once, runs VGGT
    once, then applies baseline and candidate visibility logits to a shared raw
    opacity tensor.  The paired delta therefore isolates the source residual.
    """
    paired_rows = {"baseline": [], "candidate": []}
    bridge.eval()
    model.eval()
    for index, record in enumerate(records):
        condition_count = 1 + index % 4
        fixed_probabilities = [1.0 if k == condition_count else 0.0 for k in range(1, 5)]
        views, actual_count, policy, source_meta = sample_sparse_views(
            record, protocol, 0, index, fixed_probabilities, args.max_view_mapping_cost
        )
        with tempfile.TemporaryDirectory(prefix="sparse_paired_", dir=str(args.output)) as temporary:
            generated = generator.generate(views, actual_count, Path(temporary))
            gt = load_and_preprocess_images([view["image"] for view in views], mode="pad")
            sample = {
                "scene": record["scene"],
                "input": generated["input"],
                "gt": gt,
                "features": generated["features"],
                "valid": valid_canvas_mask(
                    [dict(view, height=generated["height"], width=generated["width"]) for view in views]
                ),
                "object_mask": object_masks(views),
            }
        teacher_depth = compute_teacher_depth(model, sample["gt"], device, dtype)
        bridge.current_source_meta = source_meta
        bridge.current_features = {
            key: value[None].to(device) for key, value in sample["features"].items()
        }
        handle = model.aggregator.register_forward_hook(bridge.hook)
        try:
            with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                prediction = model(sample["input"][None].to(device))
        finally:
            handle.remove()
        raw_opacity = prediction["gaussians"]["opacity"].clone()
        candidate_logits = bridge.visibility_logits.clone()
        source_bias = bridge.last_source_bias.clone()
        baseline_logits = candidate_logits - source_bias
        predicted_depth = prediction["depth"][0].float()
        targets = list(range(actual_count, 8))
        common = {
            "scene": record["scene"],
            "condition_count": actual_count,
            "condition_policy": policy,
            "condition_views": [view["renamed_index"] for view in views[:actual_count]],
        }
        for variant, logits in (
            ("baseline", baseline_logits),
            ("candidate", candidate_logits),
        ):
            prediction["gaussians"]["opacity"] = raw_opacity.clone()
            bridge.visibility_logits = logits
            with torch.inference_mode():
                bridge.apply_visibility(prediction)
                objectives = render_objective(
                    prediction, sample["gt"].to(device), sample["object_mask"], sample["valid"],
                    targets, pose_encoding_to_extri_intri, ssim, args.render_size,
                    scene_gaussians, True,
                )
            for row in objectives["rows"]:
                row.update(depth_metrics(predicted_depth[row["slot"]], teacher_depth[row["slot"]]))
                row.update(common)
                row["target_view"] = views[row["slot"]]["renamed_index"]
                row["variant"] = variant
                paired_rows[variant].append(row)
        print(
            f"PAIRED_VAL {index + 1}/{len(records)} {record['scene']} "
            f"K={actual_count} bias={float(source_bias.abs().mean()):.8f}",
            flush=True,
        )
        del prediction, raw_opacity, teacher_depth, sample
        torch.cuda.empty_cache()

    metrics = {
        variant: summarize_validation_rows(rows, len(records))
        for variant, rows in paired_rows.items()
    }
    delta = {
        key: metrics["candidate"][key] - metrics["baseline"][key]
        for key in (
            "psnr", "ssim", "l1", "object_psnr", "object_l1", "empty_view",
            "depth_absrel", "depth_bad20", "depth_silog",
        )
    }
    return {
        "metrics": metrics,
        "delta_candidate_minus_baseline": delta,
        "rows": paired_rows,
        "paired_same_mvgen_and_vggt_forward": True,
        "test_split_accessed": False,
    }


def main() -> None:
    args = parse_args()
    probabilities = [float(value) for value in args.condition_probs.split(",")]
    if len(probabilities) != 4 or any(value < 0 for value in probabilities):
        raise ValueError("--condition-probs must contain four non-negative values")
    total_probability = sum(probabilities)
    probabilities = [value / total_probability for value in probabilities]
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("protocol does not certify that the test split is sealed")
    train_records = list(protocol["train_scenes"])
    if args.max_train_scenes is not None:
        train_records = train_records[: args.max_train_scenes]
    if args.dry_run:
        audit = []
        for index, record in enumerate(train_records[: min(32, len(train_records))]):
            views, count, policy, metadata = sample_sparse_views(
                record, protocol, 1, index, probabilities, args.max_view_mapping_cost
            )
            audit.append(
                {
                    "scene": record["scene"],
                    "condition_count": count,
                    "policy": policy,
                    "conditions": [view["renamed_index"] for view in views[:count]],
                    "targets": [view["renamed_index"] for view in views[count:]],
                    "input_target_overlap": bool(
                        set(view["renamed_index"] for view in views[:count])
                        & set(view["renamed_index"] for view in views[count:])
                    ),
                    "source_metadata_shape": list(metadata.shape),
                }
            )
        (args.output / "sampler_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16

    stage2 = torch.load(args.stage2a_checkpoint, map_location="cpu")
    bicavo = torch.load(args.bicavo_checkpoint, map_location="cpu")
    bridge = SourceAwareBiCAVOBridge(
        stage2["channels"], args.beta_fg, args.beta_bg, args.source_bias_limit,
        args.source_bias_min_conditions,
    )
    bridge.load_state_dict(bicavo["bridge"], strict=False)
    bridge.requires_grad_(False)
    bridge.visibility.requires_grad_(not args.freeze_visibility)
    bridge.source_encoder.requires_grad_(True)
    bridge.to(device)

    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    rp.load_reconstruction_checkpoint(model, Path("/root/vggt/ckpts/ckpt.pth"))
    model.load_state_dict(stage2["vggt_state"], strict=False)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).to(device).eval()
    model._release_depth = True
    model._allow_dpt_token_grad = True
    del stage2, bicavo

    optimizer_groups = [{"params": bridge.source_encoder.parameters(), "lr": args.lr}]
    if not args.freeze_visibility:
        optimizer_groups.insert(0, {"params": bridge.visibility.parameters(), "lr": args.lr})
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.01)
    resume_epoch, resume_index, global_step = 1, args.start_index, 0
    if args.resume is not None:
        resume = torch.load(args.resume, map_location="cpu")
        bridge.load_state_dict(resume["bridge"])
        if not args.reset_optimizer:
            optimizer.load_state_dict(resume["optimizer"])
        resume_epoch = int(resume["epoch"])
        resume_index = int(resume["next_index"])
        global_step = int(resume["global_step"])
        del resume

    generator = OnlineMVGen(args.base_model, args.mvgen_steps, args.mvgen_cfg, args.seed)
    if args.validation_only:
        validation_records = balanced_validation_records(
            list(protocol["validation_scenes"]), args.max_validation_scenes
        )
        if args.paired_source_validation:
            validation = validate_paired_source(
                model, bridge, generator, protocol, validation_records, args,
                probabilities, device, dtype,
            )
            destination = args.output / "paired_validation.json"
        else:
            validation = validate(
                model, bridge, generator, protocol, validation_records, args,
                probabilities, device, dtype,
            )
            destination = args.output / "validation.json"
        destination.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
        print("VALIDATION " + json.dumps(validation["metrics"], ensure_ascii=False), flush=True)
        return
    trace_path = args.output / "train_trace.jsonl"
    failure_path = args.output / "failures.jsonl"
    started = time.perf_counter()
    steps_this_run = 0
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(resume_epoch, args.epochs + 1):
        order = list(train_records)
        random.Random(args.seed + epoch).shuffle(order)
        start = resume_index if epoch == resume_epoch else 0
        for index in range(start, len(order)):
            record = order[index]
            step_started = time.perf_counter()
            try:
                views, condition_count, policy, source_meta = sample_sparse_views(
                    record, protocol, epoch, global_step, probabilities,
                    args.max_view_mapping_cost,
                )
                with tempfile.TemporaryDirectory(
                    prefix="sparse_mvgen_", dir=str(args.output)
                ) as temporary:
                    generated = generator.generate(views, condition_count, Path(temporary))
                    gt = load_and_preprocess_images([view["image"] for view in views], mode="pad")
                    sample = {
                        "scene": record["scene"],
                        "input": generated["input"],
                        "gt": gt,
                        "features": generated["features"],
                        "valid": valid_canvas_mask(
                            [dict(view, height=generated["height"], width=generated["width"]) for view in views]
                        ),
                        "object_mask": object_masks(views),
                    }
                teacher_depth = compute_teacher_depth(model, sample["gt"], device, dtype)
                target_slots = list(range(condition_count, 8))
                target_rng = random.Random(f"targets:{record['scene']}:{epoch}:{global_step}")
                target_rng.shuffle(target_slots)
                target_slots = target_slots[: min(args.targets_per_step, len(target_slots))]
                bridge.current_source_meta = source_meta
                optimizer.zero_grad(set_to_none=True)
                prediction, density_scale = run_model(model, bridge, sample, device, dtype, True)
                objectives = render_objective(
                    prediction,
                    sample["gt"].to(device),
                    sample["object_mask"],
                    sample["valid"],
                    target_slots,
                    pose_encoding_to_extri_intri,
                    ssim,
                    args.render_size,
                    scene_gaussians,
                    True,
                )
                scale_loss, foreground_scale_loss, background_scale_loss = scale_supervision(
                    bridge, sample, device
                )
                student_depth = normalized_log_depth(prediction["depth"][0].float())
                teacher_normalized = normalized_log_depth(teacher_depth.float()).to(device)
                depth_loss = F.smooth_l1_loss(
                    student_depth[target_slots], teacher_normalized[target_slots], beta=0.05
                )
                cavo_loss = (
                    objectives["foreground_shortfall"]
                    + objectives["dominance_shortfall"]
                    + 0.25 * objectives["background_excess"]
                )
                bias_trust_loss = F.relu(
                    bridge.last_source_bias.abs() - args.bias_trust_radius
                ).square().mean()
                loss = (
                    args.weight_render * objectives["render"]
                    + args.weight_object * objectives["object_rgb"]
                    + args.weight_cavo * cavo_loss
                    + args.weight_scale * scale_loss
                    + args.weight_depth * depth_loss
                    + args.weight_bias_trust * bias_trust_loss
                )
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"non-finite loss: {float(loss)}")
                loss.backward()
                nonfinite = 0
                gradient_parameters = [
                    parameter for parameter in bridge.parameters() if parameter.requires_grad
                ]
                for parameter in gradient_parameters:
                    if parameter.grad is not None:
                        nonfinite += int((~torch.isfinite(parameter.grad)).sum())
                        parameter.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        gradient_parameters, 1.0
                    )
                )
                optimizer.step()
                global_step += 1
                steps_this_run += 1
                row = {
                    "epoch": epoch,
                    "index": index,
                    "global_step": global_step,
                    "scene": record["scene"],
                    "condition_count": condition_count,
                    "condition_policy": policy,
                    "condition_views": [view["renamed_index"] for view in views[:condition_count]],
                    "target_pool": [view["renamed_index"] for view in views[condition_count:]],
                    "optimized_targets": [views[slot]["renamed_index"] for slot in target_slots],
                    "loss": float(loss),
                    "render_loss": float(objectives["render"]),
                    "object_loss": float(objectives["object_rgb"]),
                    "cavo_loss": float(cavo_loss),
                    "scale_loss": float(scale_loss),
                    "foreground_scale_loss": float(foreground_scale_loss),
                    "background_scale_loss": float(background_scale_loss),
                    "depth_loss": float(depth_loss),
                    "bias_trust_loss": float(bias_trust_loss),
                    "density_scale_mean": float(density_scale.float().mean()),
                    "source_bias_abs_mean": float(bridge.last_source_bias.abs().mean()),
                    "grad_norm": grad_norm,
                    "nonfinite_gradient_values": nonfinite,
                    "rows": objectives["rows"],
                    "seconds": time.perf_counter() - step_started,
                    "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                }
                with trace_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                if global_step % args.log_every == 0:
                    print("TRAIN " + json.dumps(row, ensure_ascii=False), flush=True)
                if global_step % args.save_every == 0:
                    save_checkpoint(
                        args.output / f"step_{global_step:07d}.pt",
                        bridge, optimizer, epoch, index + 1, global_step, args,
                    )
                    save_checkpoint(
                        args.output / "latest.pt",
                        bridge, optimizer, epoch, index + 1, global_step, args,
                    )
                if args.stop_after_steps is not None and steps_this_run >= args.stop_after_steps:
                    save_checkpoint(
                        args.output / "latest.pt",
                        bridge, optimizer, epoch, index + 1, global_step, args,
                    )
                    batch_summary = {
                        "stage": "sparse_multiview_source_visibility",
                        "status": "batch_complete",
                        "steps_this_run": steps_this_run,
                        "global_step": global_step,
                        "resume_epoch": epoch,
                        "resume_index": index + 1,
                        "test_split_accessed": False,
                        "elapsed_seconds": time.perf_counter() - started,
                        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                    }
                    (args.output / "batch_summary.json").write_text(
                        json.dumps(batch_summary, indent=2) + "\n"
                    )
                    print("BATCH_COMPLETE " + json.dumps(batch_summary), flush=True)
                    return
                del prediction, density_scale, teacher_depth, sample, loss
                torch.cuda.empty_cache()
            except Exception as error:
                failure = {
                    "epoch": epoch,
                    "index": index,
                    "global_step": global_step,
                    "scene": record["scene"],
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
                with failure_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
                print("FAILED " + json.dumps(failure, ensure_ascii=False), flush=True)
                torch.cuda.empty_cache()
                if global_step == 0:
                    raise
        resume_index = 0
        save_checkpoint(
            args.output / f"epoch_{epoch}.pt",
            bridge, optimizer, epoch + 1, 0, global_step, args,
        )
        save_checkpoint(
            args.output / "latest.pt",
            bridge, optimizer, epoch + 1, 0, global_step, args,
        )
    summary = {
        "stage": "sparse_multiview_source_visibility",
        "train_scenes_available": len(train_records),
        "global_step": global_step,
        "condition_probabilities": probabilities,
        "targets_per_step": args.targets_per_step,
        "trainable": (
            ["source/provenance encoder"]
            if args.freeze_visibility
            else ["BiCAVO visibility MLP", "source/provenance encoder"]
        ),
        "frozen": ["MVGen", "VGGT", "GeoDiff multiscale adapters and gates"],
        "fixed_route_parameters": {
            "route_alpha_l1": 0.54,
            "local_route_margin": -0.013,
            "local_fg_boost": 4.0,
        },
        "test_split_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("FINAL " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
