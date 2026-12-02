#!/usr/bin/env python3
"""Train a compressed 3D latent prior from official uCO3D Teacher splats.

This is the P1 representation gate.  It reads only train/internal-validation
manifests, never the sealed blind split.  The learned decoder must reconstruct
Teacher foreground geometry before any VGGT image token is asked to predict
the latent code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from teacher_3d_complement import deterministic_spatial_sample
from teacher_latent_transformer import TeacherLatentTransformer
from uco3d import UCO3DDataset
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder
from uco3d_real_k_adapter import load_uco3d_protocol


SH0 = 0.28209479177387814


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--point-mae-pretrained", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def choose_records(records: list[dict], count: int) -> list[dict]:
    if count > len(records):
        raise ValueError(f"requested {count} records from {len(records)}")
    return list(records[:count])


class TeacherDataset:
    def __init__(self, root: Path, records: list[dict]):
        self.records = records
        builder = UCO3DFrameDataBuilder(
            dataset_root=str(root),
            load_images=False,
            load_depths=False,
            load_depth_masks=False,
            load_masks=False,
            load_gaussian_splats=True,
            gaussian_splats_truncate_background=True,
            gaussian_splats_load_higher_order_harms=False,
            load_sparse_point_clouds=False,
            load_point_clouds=False,
            load_segmented_point_clouds=False,
            box_crop=False,
            apply_alignment=True,
            gaussian_splat_cache_size=2,
        )
        self.dataset = UCO3DDataset(
            frame_data_builder=builder,
            sqlite_metadata_file=str(root / "metadata.sqlite"),
            pick_sequences=tuple(record["sequence_name"] for record in records),
        )

    def load(self, record: dict):
        frame_number = int(record["geometry_audit"]["selected_frame_numbers"][0])
        frame = self.dataset[record["sequence_name"], frame_number]
        return frame.sequence_gaussian_splats

    def load_with_condition_cameras(self, record: dict, condition_count: int):
        """Load the Teacher splats and deterministic real conditioning cameras.

        Images are deliberately not loaded here.  The cameras are used only to
        split the Teacher into the input-visible base pool and the genuinely
        unobserved residual completion pool.
        """

        frames = [
            int(value)
            for value in record["geometry_audit"]["selected_frame_numbers"]
        ]
        if not frames:
            return None, []
        count = min(int(condition_count), len(frames))
        selected = torch.linspace(0, len(frames) - 1, count).round().long()
        loaded = [
            self.dataset[record["sequence_name"], frames[int(index)]]
            for index in selected
        ]
        return loaded[0].sequence_gaussian_splats, [item.camera for item in loaded]


@torch.no_grad()
def prepare_teacher(splats, input_points: int, target_points: int, device):
    if splats is None or len(splats) < 32:
        return None
    active = torch.isfinite(splats.means).all(dim=1)
    active &= torch.sigmoid(splats.opacities.flatten()) > 0.02
    indices = torch.nonzero(active, as_tuple=False)[:, 0]
    if indices.numel() < 32:
        return None
    maximum = max(input_points, target_points)
    indices = deterministic_spatial_sample(splats.means, indices, maximum)
    xyz = splats.means[indices].float()
    center = xyz.median(dim=0).values
    radius = torch.quantile(torch.linalg.vector_norm(xyz - center, dim=1), 0.95)
    radius = radius.clamp_min(1e-4)
    xyz = ((xyz - center) / radius).clamp(-1.5, 1.5)
    log_scale = (splats.scales[indices].float() - torch.log(radius)).clamp(-9.0, 1.0)
    opacity = torch.sigmoid(splats.opacities[indices].float()).reshape(-1, 1)
    rgb = (0.5 + SH0 * splats.sh0[indices].float()).clamp(0.0, 1.0)
    features = torch.cat((xyz, log_scale, opacity, rgb), dim=1)

    def even_sample(value: torch.Tensor, count: int) -> torch.Tensor:
        if value.shape[0] <= count:
            repeats = (count + value.shape[0] - 1) // value.shape[0]
            return value.repeat(repeats, 1)[:count]
        selected = torch.linspace(0, value.shape[0] - 1, count).round().long()
        return value[selected]

    source = even_sample(features, input_points).to(device, non_blocking=True)
    target = even_sample(features, target_points).to(device, non_blocking=True)
    return source, target, center, radius


def reconstruction_loss(prediction, target, config):
    pred_xyz = prediction["xyz"][0].float()
    target_xyz = target[:, :3].float()
    distance = torch.cdist(pred_xyz, target_xyz)
    pred_nearest, pred_index = distance.min(dim=1)
    target_nearest = distance.min(dim=0).values
    geometry = pred_nearest.mean() + target_nearest.mean()
    coverage_p95 = torch.quantile(target_nearest.detach(), 0.95)

    matched = target[pred_index]
    scale = F.smooth_l1_loss(prediction["log_scale"][0].float(), matched[:, 3:6])
    opacity = F.l1_loss(prediction["opacity"][0].float(), matched[:, 6:7])
    color = F.l1_loss(prediction["rgb"][0].float(), matched[:, 7:10])
    # Discourage query collapse without forcing uniform coverage everywhere.
    pair = torch.cdist(pred_xyz, pred_xyz)
    pair = pair + torch.eye(
        pair.shape[0], device=pair.device, dtype=pair.dtype
    ) * 10.0
    repulsion = F.relu(float(config["repulsion_distance"]) - pair.min(dim=1).values).mean()
    loss = (
        float(config["geometry_weight"]) * geometry
        + float(config["scale_weight"]) * scale
        + float(config["opacity_weight"]) * opacity
        + float(config["color_weight"]) * color
        + float(config["repulsion_weight"]) * repulsion
    )
    return loss, {
        "loss": float(loss.detach()),
        "chamfer_l2": float(geometry.detach()),
        "teacher_coverage_p95": float(coverage_p95),
        "scale_l1": float(scale.detach()),
        "opacity_l1": float(opacity.detach()),
        "color_l1": float(color.detach()),
        "repulsion": float(repulsion.detach()),
    }


def aggregate(rows):
    if not rows:
        return {}
    numeric = sorted(
        key for key, value in rows[0].items() if isinstance(value, (int, float))
    )
    return {key: float(np.mean([row[key] for row in rows])) for key in numeric}


def save_checkpoint(path, model, optimizer, step, trace, config):
    torch.save(
        {
            "step": step,
            "teacher_latent_transformer": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "trace": trace,
            "config": config,
        },
        path,
    )


def load_point_mae_transformer(model, checkpoint_path: Path) -> dict:
    """Warm-start compatible latent self-attention blocks from Point-MAE.

    Point-MAE's grouping/tokenizer and task heads remain excluded.  Only the
    384-d Transformer block weights are transferred, so the comparison tests
    representation pretraining rather than importing a ShapeNet decoder.
    """

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = checkpoint["base_model"]
    target = model.state_dict()
    copied = []
    mapping = {
        "norm1.weight": "norm1.weight",
        "norm1.bias": "norm1.bias",
        "norm2.weight": "norm2.weight",
        "norm2.bias": "norm2.bias",
        "attn.qkv.weight": "self_attn.in_proj_weight",
        "attn.proj.weight": "self_attn.out_proj.weight",
        "attn.proj.bias": "self_attn.out_proj.bias",
        "mlp.fc1.weight": "linear1.weight",
        "mlp.fc1.bias": "linear1.bias",
        "mlp.fc2.weight": "linear2.weight",
        "mlp.fc2.bias": "linear2.bias",
    }
    depth = len(model.latent_transformer.layers)
    for layer_index in range(depth):
        source_prefix = f"module.MAE_encoder.blocks.blocks.{layer_index}."
        target_prefix = f"latent_transformer.layers.{layer_index}."
        for source_suffix, target_suffix in mapping.items():
            source_key = source_prefix + source_suffix
            target_key = target_prefix + target_suffix
            if source_key not in source:
                raise KeyError(f"Point-MAE key missing: {source_key}")
            if target[target_key].shape != source[source_key].shape:
                raise ValueError(
                    f"shape mismatch {source_key} -> {target_key}: "
                    f"{tuple(source[source_key].shape)} != {tuple(target[target_key].shape)}"
                )
            target[target_key] = source[source_key]
            copied.append(target_key)
        bias_key = target_prefix + "self_attn.in_proj_bias"
        target[bias_key].zero_()
    model.load_state_dict(target)
    return {
        "source": str(checkpoint_path),
        "copied_tensor_count": len(copied),
        "copied_parameter_count": int(sum(target[key].numel() for key in copied)),
        "source_epoch": int(checkpoint.get("epoch", -1)),
    }


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed blind split guard is not active")
    train_records = choose_records(protocol["train_scenes"], int(config["train_scenes"]))
    validation_records = choose_records(
        protocol["validation_scenes"], int(config["validation_scenes"])
    )
    if args.smoke_only:
        train_records = train_records[:2]
        validation_records = validation_records[:1]
        config["steps"] = 2
    all_records = train_records + validation_records
    dataset = TeacherDataset(args.uco3d_root, all_records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model = TeacherLatentTransformer(
        point_feature_dim=10,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        output_queries=int(config["output_queries"]),
        heads=int(config["heads"]),
        latent_depth=int(config["latent_depth"]),
        decoder_depth=int(config["decoder_depth"]),
    ).to(device)
    pretrained = None
    if args.point_mae_pretrained is not None:
        pretrained = load_point_mae_transformer(model, args.point_mae_pretrained)
        print("[pretrained] " + json.dumps(pretrained), flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trace = []
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["teacher_latent_transformer"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        trace = checkpoint.get("trace", [])
        start_step = int(checkpoint["step"])

    started = time.perf_counter()
    model.train()
    steps = int(config["steps"])
    skipped = 0
    for step in range(start_step, steps):
        record = train_records[step % len(train_records)]
        splats = dataset.load(record)
        prepared = prepare_teacher(
            splats,
            int(config["input_points"]),
            int(config["output_queries"]),
            device,
        )
        if prepared is None:
            skipped += 1
            continue
        source, target, _, _ = prepared
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(source[None])
        loss, metrics = reconstruction_loss(prediction, target, config)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip"])
        )
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient at step {step + 1}")
        optimizer.step()
        row = {
            "step": step + 1,
            "scene": record["sequence_name"],
            "grad_norm": float(grad_norm),
            **metrics,
        }
        trace.append(row)
        print(
            f"[train {step + 1}/{steps}] scene={row['scene']} "
            f"loss={row['loss']:.5f} chamfer={row['chamfer_l2']:.5f} "
            f"coverage_p95={row['teacher_coverage_p95']:.5f} "
            f"grad={row['grad_norm']:.3f}",
            flush=True,
        )
        checkpoint_every = int(config["checkpoint_every"])
        if (step + 1) % checkpoint_every == 0 or step + 1 == steps:
            save_checkpoint(args.output / "last.pt", model, optimizer, step + 1, trace, config)
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")

    model.eval()
    validation_rows = []
    for index, record in enumerate(validation_records):
        prepared = prepare_teacher(
            dataset.load(record),
            int(config["input_points"]),
            int(config["output_queries"]),
            device,
        )
        if prepared is None:
            continue
        source, target, _, _ = prepared
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(source[None])
        _, metrics = reconstruction_loss(prediction, target, config)
        row = {"scene": record["sequence_name"], **metrics}
        validation_rows.append(row)
        print(
            f"[val {index + 1}/{len(validation_records)}] scene={row['scene']} "
            f"chamfer={row['chamfer_l2']:.5f} "
            f"coverage_p95={row['teacher_coverage_p95']:.5f}",
            flush=True,
        )
    validation = {
        "protocol": "uco3d_teacher_foreground_latent_autoencoder_v1",
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "rows": validation_rows,
        "aggregate": aggregate(validation_rows),
    }
    (args.output / "paired_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    summary = {
        "stage": "teacher_3d_latent_autoencoder_gate_v1",
        "completed": True,
        "steps": steps,
        "train_scenes": len(train_records),
        "validation_scenes": len(validation_rows),
        "parameter_count": parameter_count,
        "pretrained_transformer": pretrained,
        "skipped_teacher_scenes": skipped,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "aggregate": validation["aggregate"],
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

