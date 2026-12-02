#!/usr/bin/env python3
"""Quantitative plots and fixed qualitative panels for Stage-D v2."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from full_gaussian_completion_v2 import UnifiedFullGaussianModel
import train_adapointr_vggt_gaussian_bridge as legacy
import train_full_gaussian_completion_v2 as train


ROOT = Path("outputs/full_gaussian_completion_v2/gate300")
OUT = ROOT / "audit_v2"
OUT.mkdir(exist_ok=True)
DEVICE = torch.device("cuda:0")
KS = (1, 2, 4, 8)


def smooth(values, width=250):
    values = np.asarray(values, dtype=np.float64)
    usable = len(values) // width * width
    return np.median(values[:usable].reshape(-1, width), axis=1)


def save_training_curves(trace):
    x = np.arange(250, len(trace) + 1, 250)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    specs = [
        ("Loss", (("loss", "total"), ("geometry", "geometry"))),
        ("Training geometry", (("coverage", "coverage"), ("coverage_p95", "tail mean"))),
        ("F-score @ 0.05", (("fscore_005", "F-score"),)),
        ("Image reconstruction", (("render_object_l1", "target object L1"), ("condition_object_l1", "input object L1"))),
        ("Completion alpha / leakage", (("completion_object_alpha", "object alpha"), ("completion_leakage", "leakage"))),
        ("Active-slot controller", (("activity_mean", "actual"), ("desired_activity", "target"))),
    ]
    for ax, (title, series) in zip(axes.flat, specs):
        for key, label in series:
            ax.plot(x, smooth([row[key] for row in trace]), label=label, linewidth=1.5)
        ax.set_title(title); ax.set_xlabel("step"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("Stage-D 300-scene training curves (median per 250 steps)", fontsize=15)
    fig.savefig(OUT / "training_curves.png", dpi=170)
    plt.close(fig)


def save_validation_plots(rows):
    metrics = [
        ("hidden_coverage", "Hidden coverage distance", 0.12),
        ("hidden_coverage_p95", "Coverage p95", 0.35),
        ("fscore_005", "F-score @ 0.05", None),
        ("target_object_psnr_delta", "Target object PSNR delta (dB)", 0.30),
        ("target_completion_alpha", "Completion alpha on object", 0.05),
        ("target_completion_leakage", "Completion leakage", 0.10),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for ax, (key, title, threshold) in zip(axes.flat, metrics):
        data = [[row[key] for row in rows if row["K"] == k] for k in KS]
        box = ax.boxplot(data, tick_labels=[f"K{k}" for k in KS], patch_artist=True, showfliers=True)
        for patch, color in zip(box["boxes"], ("#4c78a8", "#72b7b2", "#f2cf5b", "#e45756")):
            patch.set_facecolor(color); patch.set_alpha(0.7)
        if threshold is not None:
            ax.axhline(threshold, color="black", linestyle="--", linewidth=1.2, label=f"gate {threshold:g}")
            ax.legend(fontsize=8)
        ax.set_title(title); ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Stage-D internal validation distributions (30 scenes per K)", fontsize=15)
    fig.savefig(OUT / "validation_distributions.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for ax, k in zip(axes, (1, 2, 4)):
        group = [row for row in rows if row["K"] == k]
        sc = ax.scatter(
            [row["hidden_coverage"] for row in group],
            [row["target_object_psnr_delta"] for row in group],
            c=[row["target_completion_leakage"] for row in group],
            cmap="magma", s=55, edgecolors="white", linewidths=0.5,
        )
        ax.axvline(0.12, color="black", linestyle="--"); ax.axhline(0.30, color="black", linestyle="--")
        ax.set_title(f"K={k}"); ax.set_xlabel("hidden coverage (lower better)")
        ax.set_ylabel("target object PSNR delta (dB)"); ax.grid(alpha=0.2)
        fig.colorbar(sc, ax=ax, label="leakage")
    fig.suptitle("2D gain does not imply correct 3D completion", fontsize=15)
    fig.savefig(OUT / "coverage_vs_psnr.png", dpi=170)
    plt.close(fig)


def to_rgb(tensor):
    array = (tensor.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(array)


def scalar_rgb(tensor, cmap="viridis"):
    value = tensor.detach().float().clamp(0, 1).cpu().numpy()
    array = (plt.get_cmap(cmap)(value)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(array)


def selected_rows(rows, k):
    group = sorted((row for row in rows if row["K"] == k), key=lambda row: row["hidden_coverage"])
    return [("best", group[0]), ("median", group[len(group) // 2]), ("worst", group[-1])]


@torch.no_grad()
def render_audits(model, cases, rows):
    case_by_key = {(case["scene"], int(case["K"])): case for case in cases}
    geometry_payload = {}
    for k in KS:
        rendered_rows = []
        geometry_payload[k] = []
        for rank, metric in selected_rows(rows, k):
            case = train.move_case(case_by_key[(metric["scene"], k)], DEVICE)
            prediction = model(case["visible"], case["evidence"], case["image_evidence"], hard_split=True)
            count = int(prediction["visible_count"])
            keys = ("xyz", "scale", "rotation", "opacity", "color")
            full = {key: prediction[key][0] for key in keys}
            baseline = {key: prediction[key][0, :count] for key in keys}
            completion = {key: prediction[key][0, count:] for key in keys}
            render_hw = train.proportional_hw(case["source_hw"], 160)
            intrinsics = legacy.scale_intrinsics(case["target_intrinsics"], render_hw, source_hw=case["source_hw"])
            bottom = case["target_extrinsics"].new_tensor([[0.0, 0.0, 0.0, 1.0]])
            slot = 0
            target = F.interpolate(case["target_gt"][slot:slot+1].float(), render_hw, mode="bilinear", align_corners=False, antialias=True)[0]
            input_view = F.interpolate(case["condition_gt"][:1].float(), render_hw, mode="bilinear", align_corners=False, antialias=True)[0]
            base_rgb, _ = legacy.rasterize(baseline, case["target_extrinsics"][slot], intrinsics[slot], bottom, render_hw)
            full_rgb, _ = legacy.rasterize(full, case["target_extrinsics"][slot], intrinsics[slot], bottom, render_hw)
            completion_rgb, completion_alpha = legacy.rasterize(completion, case["target_extrinsics"][slot], intrinsics[slot], bottom, render_hw)
            error = (full_rgb - target).abs().mean(0).clamp(0, 0.35) / 0.35
            images = [
                to_rgb(input_view), to_rgb(target), to_rgb(base_rgb), to_rgb(full_rgb),
                to_rgb(completion_rgb), scalar_rgb(completion_alpha, "viridis"), scalar_rgb(error, "inferno"),
            ]
            header = (
                f"{rank.upper()}  {metric['scene']}  coverage={metric['hidden_coverage']:.3f}  "
                f"p95={metric['hidden_coverage_p95']:.3f}  dPSNR={metric['target_object_psnr_delta']:+.2f}dB  "
                f"alpha={metric['target_completion_alpha']:.2f}  leak={metric['target_completion_leakage']:.2f}"
            )
            row = Image.new("RGB", (sum(im.width for im in images), images[0].height + 48), "white")
            draw = ImageDraw.Draw(row); draw.text((5, 4), header, fill="black")
            left = 0
            for label, image in zip(("input", "target GT", "visible only", "unified full", "completion only", "completion alpha", "abs error"), images):
                draw.text((left + 4, 25), label, fill="black"); row.paste(image, (left, 48)); left += image.width
            rendered_rows.append(row)
            active = completion["opacity"][:, 0] > 0.02
            geometry_payload[k].append((
                rank, metric,
                case["visible"]["xyz"][0].detach().float().cpu().numpy(),
                completion["xyz"][active].detach().float().cpu().numpy(),
                case["hidden_xyz"][0].detach().float().cpu().numpy(),
            ))
            del case, prediction
        montage = Image.new("RGB", (rendered_rows[0].width, sum(row.height for row in rendered_rows) + 32), "white")
        draw = ImageDraw.Draw(montage); draw.text((5, 6), f"K={k}: best / median / worst by hidden coverage", fill="black")
        top = 32
        for row in rendered_rows: montage.paste(row, (0, top)); top += row.height
        montage.save(OUT / f"qualitative_k{k}.png")
    save_geometry_projections(geometry_payload)


def save_geometry_projections(payload):
    for k in KS:
        fig, axes = plt.subplots(3, 3, figsize=(11, 11), constrained_layout=True)
        for row_index, (rank, metric, visible, completion, hidden) in enumerate(payload[k]):
            rng = np.random.default_rng(20261201 + k + row_index)
            def sample(x, n=1200):
                return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]
            visible_s, completion_s, hidden_s = sample(visible), sample(completion), sample(hidden)
            combined = np.concatenate((visible_s, completion_s, hidden_s), axis=0)
            limit = float(np.quantile(np.abs(combined), 0.99)); limit = max(0.4, min(2.0, limit * 1.1))
            for col, (a, b, name) in enumerate(((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))):
                ax = axes[row_index, col]
                ax.scatter(hidden_s[:, a], hidden_s[:, b], s=2, c="#bdbdbd", alpha=0.35, label="Teacher hidden")
                ax.scatter(completion_s[:, a], completion_s[:, b], s=2, c="#f28e2b", alpha=0.45, label="completion")
                ax.scatter(visible_s[:, a], visible_s[:, b], s=3, c="#4e79a7", alpha=0.55, label="visible")
                ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_aspect("equal"); ax.grid(alpha=0.15)
                ax.set_title(f"{rank} {name}  cov={metric['hidden_coverage']:.3f}")
                if row_index == 0 and col == 0: ax.legend(fontsize=7, loc="upper right")
        fig.suptitle(f"K={k} canonical geometry projections", fontsize=15)
        fig.savefig(OUT / f"geometry_k{k}.png", dpi=170)
        plt.close(fig)


def main():
    trace = [json.loads(line) for line in (ROOT / "train_trace.jsonl").open()]
    gate = json.loads((ROOT / "validation_gate.json").read_text())
    cases = torch.load(ROOT / "validation_cases.pt", map_location="cpu", weights_only=False)
    save_training_curves(trace)
    save_validation_plots(gate["rows"])
    model = UnifiedFullGaussianModel(query_count=1024, hidden_dim=192, heads=8, depth=4).to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "last.pt", map_location="cpu", weights_only=False)["model"])
    model.eval()
    render_audits(model, cases, gate["rows"])
    manifest = {
        "selection": "best/median/worst hidden coverage per K",
        "files": sorted(path.name for path in OUT.glob("*.png")),
        "blind_test_accessed": False,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
