#!/usr/bin/env python3
"""Evaluate frozen Gaussian completion on native HxW=518x924 uCO3D frames.

The script reports two explicitly separated protocols:

* input reconstruction, rendered with VGGT-predicted input cameras;
* held-out target completion, rendered with the frozen internal camera-alignment
  protocol.

No target image enters the reconstruction or completion prediction.  The
sealed blind manifest is never loaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import lpips
import numpy as np
from PIL import Image, ImageDraw
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "vendor")]

from completion_head import append_completion
from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_geodiff_vggt_stage1 import scene_gaussians
from train_visibility_complement_field import decode_field, load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


# uCO3D source frames are landscape HxW=1080x1920.  The reconstruction
# protocol resizes them to landscape HxW=518x924.  Keep this ordering explicit:
# reversing it to 924x518 anisotropically compresses circles into ellipses and
# invalidates the camera intrinsics.
RECT_HW = (518, 924)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit-scenes", type=int)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--target-views", type=int, default=4)
    parser.add_argument("--scene")
    return parser.parse_args()


def metric_payload(rgb, alpha, target, mask, valid, perceptual):
    base = view_metrics(rgb, alpha, target, mask, valid)
    with torch.inference_mode():
        lpips_value = perceptual(
            rgb[None] * 2.0 - 1.0,
            target[None] * 2.0 - 1.0,
        ).mean()
    return {
        "psnr": float(base["psnr"]),
        "ssim": float(base["ssim"]),
        "lpips": float(lpips_value),
        "l1": float(base["l1"]),
        "object_psnr": float(base["object_psnr"]),
        "object_l1": float(base["object_l1"]),
    }


def mean_metrics(rows):
    if not rows:
        return {}
    metric_names = (
        "psnr",
        "ssim",
        "lpips",
        "l1",
        "object_psnr",
        "object_l1",
    )
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in metric_names
    }


def gaussian_statistics(gaussians):
    opacity = gaussians["opacity"].float().reshape(-1)
    scale = gaussians["scale"].float().reshape(-1, 3)
    color = gaussians["color"].float().reshape(-1, gaussians["color"].shape[-1])
    xyz = gaussians["xyz"].float().reshape(-1, 3)
    bbox_min = xyz.amin(dim=0)
    bbox_max = xyz.amax(dim=0)
    return {
        "gaussian_count": int(len(opacity)),
        "effective_opacity_ratio_0p01": float((opacity > 0.01).float().mean()),
        "effective_opacity_ratio_0p05": float((opacity > 0.05).float().mean()),
        "opacity_mean": float(opacity.mean()),
        "scale_mean": [float(value) for value in scale.mean(dim=0)],
        "scale_p95": [
            float(torch.quantile(scale[:, axis], 0.95)) for axis in range(3)
        ],
        "scale_max": [float(value) for value in scale.amax(dim=0)],
        "color_mean": [float(value) for value in color.mean(dim=0)],
        "color_std": [float(value) for value in color.std(dim=0)],
        "color_min": [float(value) for value in color.amin(dim=0)],
        "color_max": [float(value) for value in color.amax(dim=0)],
        "bbox_min": [float(value) for value in bbox_min],
        "bbox_max": [float(value) for value in bbox_max],
        "bbox_extent": [float(value) for value in bbox_max - bbox_min],
    }


def save_pair(path, target, render, valid, title):
    valid_np = valid.detach().cpu().numpy() > 0.5

    def image(value):
        array = value.detach().permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0)
        array[~valid_np] = 0.35
        return (array * 255.0).astype(np.uint8)

    pair = np.concatenate((image(target), image(render)), axis=1)
    header = np.zeros((26, pair.shape[1], 3), dtype=np.uint8)
    canvas = Image.fromarray(np.concatenate((header, pair), axis=0))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"GT | RENDER  {title}", fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def render_views(
    gaussians,
    extrinsics,
    intrinsics,
    targets,
    masks,
    valids,
    frame_numbers,
    perceptual,
    output_dir,
    prefix,
    save_images,
):
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    rows = []
    for index in range(len(extrinsics)):
        rgb, alpha = rasterize(
            gaussians,
            extrinsics[index],
            intrinsics[index],
            bottom,
            RECT_HW,
        )
        target = targets[index].float().to(rgb.device)
        mask = masks[index].float().to(rgb.device)
        valid = valids[index].float().to(rgb.device)
        metrics = metric_payload(rgb, alpha, target, mask, valid, perceptual)
        rows.append({
            "index": index,
            "frame_number": int(frame_numbers[index]),
            **metrics,
        })
        if save_images:
            filename = (
                f"{prefix}_{index:02d}_frame{int(frame_numbers[index]):04d}_"
                f"rpsnr{metrics['psnr']:.2f}_ssim{metrics['ssim']:.4f}_"
                f"lpips{metrics['lpips']:.4f}_l1{metrics['l1']:.4f}.png"
            )
            save_pair(
                output_dir / filename,
                target,
                rgb,
                valid,
                f"PSNR={metrics['psnr']:.3f} SSIM={metrics['ssim']:.4f} "
                f"LPIPS={metrics['lpips']:.4f}",
            )
    return rows


def load_completed(path):
    completed = set()
    if not path.exists():
        return completed
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        completed.add((row["scene"], int(row["condition_count"])))
    return completed


def main():
    args = parse_args()
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("invalid shard index")
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed split guard is not active")
    records = list(protocol["validation_scenes"])
    if args.scene is not None:
        records = [record for record in records if record["sequence_name"] == args.scene]
        if not records:
            raise ValueError(f"scene not found in internal validation split: {args.scene}")
    records = records[args.shard_index :: args.num_shards]
    if args.limit_scenes is not None:
        records = records[: args.limit_scenes]
    args.output.mkdir(parents=True, exist_ok=True)
    rows_path = args.output / "rows.jsonl"
    completed = load_completed(rows_path)

    adapter = UCO3DRealKAdapter(
        args.uco3d_root,
        records,
        image_size=RECT_HW,
        load_teacher_gaussians=False,
    )
    device = torch.device("cuda:0")
    dtype = (
        torch.bfloat16
        if torch.cuda.get_device_capability(device)[0] >= 8
        else torch.float16
    )
    model_args = argparse.Namespace(
        stage2a=args.stage2a,
        initial_field=args.field,
        resume_checkpoint=None,
        initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, field, _ = load_model_and_field(model_args, config, device)
    field.eval()
    perceptual = lpips.LPIPS(net="alex").eval().to(device)

    jobs = [(record, k) for record in records for k in args.condition_counts]
    total = len(jobs)
    for job_index, (record, k) in enumerate(jobs, start=1):
        scene = record["sequence_name"]
        if (scene, int(k)) in completed:
            print(f"[skip {job_index}/{total}] scene={scene} K={k}", flush=True)
            continue
        print(f"[eval {job_index}/{total}] scene={scene} K={k}", flush=True)
        started = time.perf_counter()
        sample = adapter.load_sample(
            record,
            step=300000 + job_index,
            condition_count=int(k),
            target_count=int(args.target_views),
            policy="distributed",
        )
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        infer_started = time.perf_counter()
        prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
        with torch.inference_mode():
            completion, _, _, frame, _ = decode_field(
                field, prediction, tokens, sample, config, force_prior=True
            )
        torch.cuda.synchronize(device)
        infer_seconds = time.perf_counter() - infer_started

        base = scene_gaussians(prediction, sample["valid"])
        candidate = append_completion(base, completion)
        input_extrinsics, input_intrinsics, _ = prepare_cameras(
            prediction, RECT_HW, source_hw=RECT_HW
        )
        target_extrinsics, target_intrinsics, alignment = align_dataset_cameras(
            prediction,
            sample,
            frame,
            device,
            mode=str(config.get("camera_alignment_mode", "hybrid_condition_sim3")),
        )

        scene_dir = args.output / "scenes" / scene / f"k{k}"
        render_started = time.perf_counter()
        baseline_input = render_views(
            base,
            input_extrinsics,
            input_intrinsics,
            sample["condition_gt"],
            sample["condition_mask"],
            sample["valid"],
            [view["frame_number"] for view in sample["condition_views"]],
            perceptual,
            scene_dir / "baseline_input",
            "input",
            False,
        )
        candidate_input = render_views(
            candidate,
            input_extrinsics,
            input_intrinsics,
            sample["condition_gt"],
            sample["condition_mask"],
            sample["valid"],
            [view["frame_number"] for view in sample["condition_views"]],
            perceptual,
            scene_dir,
            "input",
            True,
        )
        baseline_target = render_views(
            base,
            target_extrinsics,
            target_intrinsics,
            sample["target_gt"],
            sample["target_mask"],
            sample["target_valid"],
            [view["frame_number"] for view in sample["target_views"]],
            perceptual,
            scene_dir / "baseline_target",
            "target",
            False,
        )
        candidate_target = render_views(
            candidate,
            target_extrinsics,
            target_intrinsics,
            sample["target_gt"],
            sample["target_mask"],
            sample["target_valid"],
            [view["frame_number"] for view in sample["target_views"]],
            perceptual,
            scene_dir,
            "target",
            True,
        )
        torch.cuda.synchronize(device)
        render_seconds = time.perf_counter() - render_started

        row = {
            "scene": scene,
            "condition_count": int(k),
            "input_hw": list(RECT_HW),
            "input_baseline_views": baseline_input,
            "input_candidate_views": candidate_input,
            "target_baseline_views": baseline_target,
            "target_candidate_views": candidate_target,
            "input_baseline_mean": mean_metrics(baseline_input),
            "input_candidate_mean": mean_metrics(candidate_input),
            "target_baseline_mean": mean_metrics(baseline_target),
            "target_candidate_mean": mean_metrics(candidate_target),
            "base_gaussians": gaussian_statistics(base),
            "candidate_gaussians": gaussian_statistics(candidate),
            "alignment": alignment,
            "infer_seconds": infer_seconds,
            "render_metrics_seconds": render_seconds,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "elapsed_seconds": time.perf_counter() - started,
            "test_split_accessed": False,
        }
        with rows_path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row) + "\n")
        (scene_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
        current = row["input_candidate_mean"]
        target = row["target_candidate_mean"]
        print(
            f"[done {job_index}/{total}] {scene} K={k} "
            f"PSNR={current['psnr']:.3f} SSIM={current['ssim']:.4f} "
            f"LPIPS={current['lpips']:.4f} L1={current['l1']:.4f} "
            f"target_PSNR={target['psnr']:.3f} "
            f"infer={infer_seconds:.2f}s render_metrics={render_seconds:.2f}s",
            flush=True,
        )
        del sample, prediction, tokens, completion, base, candidate
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
