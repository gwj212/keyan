"""Training-only 3D visibility-complement targets from uCO3D object splats.

The official foreground Gaussian is never an inference input.  It is used to
construct a deterministic set target containing teacher splats that are not
visible from the real conditioning cameras but are visible from at least one
held-out real camera.
"""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F

from uco3d import render_splats
from uco3d.dataset_utils.data_types import join_uco3d_cameras_as_batch


@torch.no_grad()
def projected_visibility(
    splats,
    cameras: list,
    render_size: int | tuple[int, int],
    device: torch.device,
    cell_size: int = 4,
    opacity_threshold: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate per-camera visible splats with projected-center z-binning."""

    if not cameras:
        raise ValueError("at least one camera is required")
    render_height, render_width = (
        (int(render_size), int(render_size))
        if isinstance(render_size, int)
        else (int(render_size[0]), int(render_size[1]))
    )
    camera_batch = join_uco3d_cameras_as_batch(cameras)
    _, rendered_alpha, info = render_splats(
        cameras=camera_batch,
        splats=splats,
        render_size=(render_height, render_width),
        device=str(device),
        near_plane=0.01,
    )
    means2d = info["means2d"]
    depths = info["depths"]
    radii = info["radii"].amax(dim=-1)
    opacity = torch.sigmoid(splats.opacities.flatten()).to(device)
    splat_scale = torch.exp(splats.scales).amax(dim=-1).to(device)
    grid_width = math.ceil(render_width / cell_size)
    grid_height = math.ceil(render_height / cell_size)
    visibility = []
    for camera_index in range(means2d.shape[0]):
        x = torch.floor(means2d[camera_index, :, 0] / cell_size).long()
        y = torch.floor(means2d[camera_index, :, 1] / cell_size).long()
        valid = (
            (radii[camera_index] > 0)
            & (depths[camera_index] > 0)
            & (opacity > opacity_threshold)
            & (x >= 0)
            & (x < grid_width)
            & (y >= 0)
            & (y < grid_height)
        )
        cell = y * grid_width + x
        z_buffer = torch.full(
            (grid_width * grid_height,),
            float("inf"),
            dtype=depths.dtype,
            device=device,
        )
        z_buffer.scatter_reduce_(
            0,
            cell[valid],
            depths[camera_index, valid],
            reduce="amin",
            include_self=True,
        )
        safe_cell = cell.clamp(0, grid_width * grid_height - 1)
        # A small depth-relative tolerance plus twice the largest splat axis
        # prevents a coarse bin from rejecting the visible surface thickness.
        tolerance = torch.maximum(
            2.0 * splat_scale,
            0.005 * depths[camera_index].clamp_min(0.0),
        )
        visible = valid & (
            depths[camera_index] <= z_buffer[safe_cell] + tolerance
        )
        visibility.append(visible)
    return torch.stack(visibility), rendered_alpha[..., 0]


def _subset_splats(splats, indices: torch.Tensor):
    """Index every per-Gaussian tensor while preserving dataclass metadata."""

    count = int(splats.means.shape[0])
    updates = {}
    for field in dataclasses.fields(splats):
        value = getattr(splats, field.name)
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == count:
            updates[field.name] = value[indices.to(value.device)]
    return dataclasses.replace(splats, **updates)


@torch.no_grad()
def teacher_latent_descriptor(
    teacher_splats,
    condition_cameras: list,
    target_cameras: list,
    target_masks: torch.Tensor,
    frame,
    similarity: dict[str, torch.Tensor],
    alignment_metrics: dict[str, float],
    canonical_directions: torch.Tensor,
    latent_dim: int,
    render_size: int | tuple[int, int],
    maximum_teacher_points: int,
    device: torch.device,
    maximum_centre_alignment_error: float = 0.5,
    maximum_rotation_alignment_degrees: float = 25.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compress the missing Teacher surface into a canonical 3D latent target.

    Half of the descriptor stores soft occupied mass in canonical Fibonacci
    directions and half stores the opacity-weighted log radius in the same
    directions.  It is a deterministic training target for the condition-only
    latent prior, not an inference input.  This avoids brittle point matching
    while still transferring genuinely 3D, view-complement information.
    """

    if latent_dim <= 0 or latent_dim % 2 != 0:
        raise ValueError("teacher latent descriptor requires a positive even latent_dim")
    direction_count = latent_dim // 2
    if canonical_directions.shape[0] < direction_count:
        raise ValueError("not enough canonical directions for teacher latent")
    direction_indices = torch.linspace(
        0,
        canonical_directions.shape[0] - 1,
        direction_count,
        device=canonical_directions.device,
    ).round().long()
    directions = canonical_directions[direction_indices]
    descriptor = directions.new_zeros(latent_dim)

    visibility, rendered_alpha = projected_visibility(
        teacher_splats,
        condition_cameras + target_cameras,
        render_size,
        device,
    )
    condition_count = len(condition_cameras)
    teacher_target_alpha = rendered_alpha[condition_count:]
    teacher_target_mask = F.interpolate(
        target_masks[:, None].float().to(device),
        (render_size, render_size),
        mode="nearest",
    )[:, 0] >= 0.5
    prediction_mask = teacher_target_alpha >= 0.5
    intersection = (prediction_mask & teacher_target_mask).flatten(1).sum(1)
    union = (prediction_mask | teacher_target_mask).flatten(1).sum(1)
    alignment_iou = (intersection.float() / union.clamp_min(1).float()).mean()
    empty_view_rate = (
        teacher_target_alpha.flatten(1).mean(1) < 0.01
    ).float().mean()

    condition_visible = visibility[:condition_count].any(dim=0)
    target_visible = visibility[condition_count:].any(dim=0)
    complement_indices = torch.nonzero(
        target_visible & ~condition_visible, as_tuple=False
    )[:, 0]
    original_count = int(complement_indices.numel())
    complement_indices = deterministic_spatial_sample(
        teacher_splats.means.to(device),
        complement_indices,
        maximum_teacher_points,
    )

    scale = similarity["scale"].to(device)
    rotation = similarity["rotation"].to(device)
    translation = similarity["translation"].to(device)
    teacher_xyz = teacher_splats.means.to(device)[complement_indices]
    teacher_xyz = scale * (teacher_xyz @ rotation.T) + translation
    teacher_xyz = (
        teacher_xyz - frame.centre[None]
    ) / frame.radius.clamp_min(1e-6)
    finite = torch.isfinite(teacher_xyz).all(dim=1)
    finite &= teacher_xyz.abs().amax(dim=1) < 3.0
    complement_indices = complement_indices[finite]
    teacher_xyz = teacher_xyz[finite]
    teacher_opacity = torch.sigmoid(
        teacher_splats.opacities.to(device).flatten()[complement_indices]
    )

    centre_error = float(
        alignment_metrics.get("condition_centre_alignment_error", float("inf"))
    )
    rotation_error = float(
        alignment_metrics.get("condition_rotation_alignment_deg", float("inf"))
    )
    alignment_failed = (
        float(alignment_iou) < 0.5
        or float(empty_view_rate) > 0.5
        or not math.isfinite(centre_error)
        or not math.isfinite(rotation_error)
        or centre_error > float(maximum_centre_alignment_error)
        or rotation_error > float(maximum_rotation_alignment_degrees)
    )
    if teacher_xyz.shape[0] < 8 or alignment_failed:
        return descriptor, {
            "teacher_latent_complement_count": float(original_count),
            "teacher_latent_sampled_count": float(teacher_xyz.shape[0]),
            "teacher_latent_occupied_bins": 0.0,
            "teacher_latent_mass_mean": 0.0,
            "teacher_latent_radius_mean": 0.0,
            "teacher_latent_alignment_iou": float(alignment_iou),
            "teacher_latent_skipped": 1.0,
        }

    radius = torch.linalg.vector_norm(teacher_xyz, dim=-1).clamp_min(1e-5)
    unit = teacher_xyz / radius[:, None]
    assigned = (unit @ directions.T).argmax(dim=-1)
    mass = directions.new_zeros(direction_count)
    weighted_log_radius = directions.new_zeros(direction_count)
    mass.scatter_add_(0, assigned, teacher_opacity)
    weighted_log_radius.scatter_add_(
        0, assigned, teacher_opacity * radius.log().clamp(-2.0, 2.0)
    )
    occupied = mass > 1e-5
    mean_log_radius = weighted_log_radius / mass.clamp_min(1e-5)
    # Saturating mass avoids making the descriptor depend on Teacher splat
    # tessellation density.  Radius is occupancy-gated and normalized to a
    # bounded range suitable for the initially standard-normal latent head.
    occupancy_descriptor = 1.0 - torch.exp(-mass / 4.0)
    radius_descriptor = occupancy_descriptor * torch.tanh(mean_log_radius)
    descriptor = torch.cat((occupancy_descriptor, radius_descriptor))
    return descriptor, {
        "teacher_latent_complement_count": float(original_count),
        "teacher_latent_sampled_count": float(teacher_xyz.shape[0]),
        "teacher_latent_occupied_bins": float(occupied.sum()),
        "teacher_latent_mass_mean": float(occupancy_descriptor.mean()),
        "teacher_latent_radius_mean": float(
            radius_descriptor[occupied].mean() if occupied.any() else 0.0
        ),
        "teacher_latent_alignment_iou": float(alignment_iou),
        "teacher_latent_skipped": 0.0,
    }


def teacher_ray_distillation_loss(
    completion: dict[str, torch.Tensor],
    teacher_splats,
    condition_cameras: list,
    target_cameras: list,
    target_masks: torch.Tensor,
    target_valid: torch.Tensor,
    target_extrinsics: torch.Tensor,
    target_intrinsics: torch.Tensor,
    similarity: dict[str, torch.Tensor],
    alignment_metrics: dict[str, float],
    render_size: int,
    maximum_teacher_points: int,
    device: torch.device,
    maximum_centre_alignment_error: float = 0.5,
    maximum_rotation_alignment_degrees: float = 25.0,
    alpha_weight: float = 0.25,
    depth_weight: float = 1.0,
    source_hw: tuple[int, int] = (518, 518),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Distil the missing Teacher surface in corresponding target rays.

    Point-to-point supervision is brittle under small Teacher-to-VGGT Sim(3)
    residuals.  Rendering the missing Teacher splats in their native cameras
    and the student object completion in the aligned student cameras makes the
    correspondence pixel/ray based.  Teacher depth is scaled into the student
    gauge by the fitted Sim(3) scale; target RGB is never used as geometry.
    """

    from gsplat import rasterization

    render_height, render_width = (
        (int(render_size), int(render_size))
        if isinstance(render_size, int)
        else (int(render_size[0]), int(render_size[1]))
    )
    object_selector = completion["branch_id"] == 0
    student = {
        key: completion[key][object_selector]
        for key in ("xyz", "rotation", "scale", "opacity", "color")
    }
    zero = student["xyz"].sum() * 0.0
    with torch.no_grad():
        visibility, full_alpha = projected_visibility(
            teacher_splats,
            condition_cameras + target_cameras,
            render_size,
            device,
        )
        condition_count = len(condition_cameras)
        condition_visible = visibility[:condition_count].any(dim=0)
        target_visible = visibility[condition_count:].any(dim=0)
        complement_indices = torch.nonzero(
            target_visible & ~condition_visible, as_tuple=False
        )[:, 0]
        original_count = int(complement_indices.numel())
        complement_indices = deterministic_spatial_sample(
            teacher_splats.means.to(device),
            complement_indices,
            maximum_teacher_points,
        )

        mask = F.interpolate(
            target_masks[:, None].float().to(device),
            (render_height, render_width),
            mode="nearest",
        )[:, 0] >= 0.5
        valid_canvas = F.interpolate(
            target_valid[:, None].float().to(device),
            (render_height, render_width),
            mode="nearest",
        )[:, 0] >= 0.5
        teacher_full_alpha = full_alpha[condition_count:]
        teacher_prediction_mask = teacher_full_alpha >= 0.5
        intersection = (teacher_prediction_mask & mask).flatten(1).sum(1)
        union = (teacher_prediction_mask | mask).flatten(1).sum(1)
        alignment_iou = (intersection.float() / union.clamp_min(1).float()).mean()
        empty_view_rate = (
            teacher_full_alpha.flatten(1).mean(1) < 0.01
        ).float().mean()

        centre_alignment_error = float(
            alignment_metrics.get("condition_centre_alignment_error", float("inf"))
        )
        rotation_alignment_degrees = float(
            alignment_metrics.get("condition_rotation_alignment_deg", float("inf"))
        )
        alignment_failed = (
            float(alignment_iou) < 0.5
            or float(empty_view_rate) > 0.5
            or not math.isfinite(centre_alignment_error)
            or not math.isfinite(rotation_alignment_degrees)
            or centre_alignment_error > float(maximum_centre_alignment_error)
            or rotation_alignment_degrees > float(maximum_rotation_alignment_degrees)
        )
        if complement_indices.numel() < 8 or alignment_failed:
            return zero, {
                "teacher_ray_complement_count": float(original_count),
                "teacher_ray_sampled_count": float(complement_indices.numel()),
                "teacher_ray_support_pixels": 0.0,
                "teacher_ray_alpha_loss": 0.0,
                "teacher_ray_depth_loss": 0.0,
                "teacher_ray_student_coverage": 0.0,
                "teacher_ray_alignment_iou": float(alignment_iou),
                "teacher_ray_skipped": 1.0,
            }

        missing_splats = _subset_splats(teacher_splats, complement_indices)
        teacher_depth_render, teacher_alpha, _ = render_splats(
            cameras=join_uco3d_cameras_as_batch(target_cameras),
            splats=missing_splats,
            render_size=(render_height, render_width),
            device=str(device),
            near_plane=0.01,
            render_mode="ED",
        )
        teacher_depth = teacher_depth_render[..., 0]
        teacher_alpha = teacher_alpha[..., 0]
        teacher_depth = teacher_depth * similarity["scale"].to(device).abs()
        support = (
            (teacher_alpha > 0.02)
            & mask
            & valid_canvas
            & torch.isfinite(teacher_depth)
            & (teacher_depth > 1e-5)
        )

    if int(support.sum()) < 100:
        return zero, {
            "teacher_ray_complement_count": float(original_count),
            "teacher_ray_sampled_count": float(complement_indices.numel()),
            "teacher_ray_support_pixels": float(support.sum()),
            "teacher_ray_alpha_loss": 0.0,
            "teacher_ray_depth_loss": 0.0,
            "teacher_ray_student_coverage": 0.0,
            "teacher_ray_alignment_iou": float(alignment_iou),
            "teacher_ray_skipped": 1.0,
        }

    source_height, source_width = int(source_hw[0]), int(source_hw[1])
    intrinsics_scale = target_intrinsics.new_tensor(
        [
            [render_width / source_width, 0, 0],
            [0, render_height / source_height, 0],
            [0, 0, 1],
        ]
    )
    intrinsics = intrinsics_scale[None] @ target_intrinsics
    bottom = target_extrinsics.new_tensor([0.0, 0.0, 0.0, 1.0])
    viewmats = torch.cat(
        (
            target_extrinsics,
            bottom[None, None].expand(len(target_extrinsics), -1, -1),
        ),
        dim=1,
    )
    rendered, student_alpha, _ = rasterization(
        means=student["xyz"],
        quats=student["rotation"],
        scales=student["scale"],
        opacities=student["opacity"].squeeze(-1),
        colors=student["color"],
        viewmats=viewmats,
        Ks=intrinsics,
        width=render_width,
        height=render_height,
        sh_degree=None,
        near_plane=0.01,
        far_plane=1e10,
        render_mode="ED",
    )
    student_depth = rendered[..., 0]
    student_alpha = student_alpha[..., 0]
    weight = teacher_alpha[support].detach().clamp_min(0.02)
    alpha_loss = (
        (student_alpha[support] - teacher_alpha[support]).abs() * weight
    ).sum() / weight.sum().clamp_min(1e-6)
    # An absent student surface has zero expected depth.  Direct log(depth)
    # gives it an unbounded 1/depth derivative and was the source of rare
    # 1e3--1e4 gradient spikes.  Occupancy is learned by alpha everywhere;
    # depth becomes active only after the student has non-trivial coverage.
    depth_support = support & torch.isfinite(student_depth)
    depth_support &= student_alpha.detach() > 0.02
    depth_support &= student_depth.detach() > 0.0
    if int(depth_support.sum()) >= 100:
        depth_scale = torch.median(
            teacher_depth[depth_support].detach()
        ).clamp_min(1e-2)
        student_log_depth = torch.log1p(
            student_depth[depth_support].clamp_min(0.0) / depth_scale
        )
        teacher_log_depth = torch.log1p(
            teacher_depth[depth_support].clamp_min(0.0) / depth_scale
        )
        depth_weight_values = teacher_alpha[depth_support].detach().clamp_min(0.02)
        depth_residual = F.smooth_l1_loss(
            student_log_depth, teacher_log_depth, reduction="none"
        )
        depth_loss = (
            depth_residual * depth_weight_values
        ).sum() / depth_weight_values.sum().clamp_min(1e-6)
    else:
        depth_loss = student_depth.sum() * 0.0
    loss = float(alpha_weight) * alpha_loss + float(depth_weight) * depth_loss
    return loss, {
        "teacher_ray_complement_count": float(original_count),
        "teacher_ray_sampled_count": float(complement_indices.numel()),
        "teacher_ray_support_pixels": float(support.sum()),
        "teacher_ray_alpha_loss": float(alpha_loss.detach()),
        "teacher_ray_depth_loss": float(depth_loss.detach()),
        "teacher_ray_student_coverage": float(student_alpha[support].mean().detach()),
        "teacher_ray_alignment_iou": float(alignment_iou),
        "teacher_ray_skipped": 0.0,
    }


@torch.no_grad()
def deterministic_spatial_sample(
    points: torch.Tensor,
    indices: torch.Tensor,
    maximum: int,
    voxel_resolution: int = 64,
) -> torch.Tensor:
    """Select broad deterministic spatial coverage without quadratic FPS."""

    if indices.numel() <= maximum:
        return indices
    selected_points = points[indices]
    lower = selected_points.amin(dim=0)
    extent = (selected_points.amax(dim=0) - lower).clamp_min(1e-6)
    quantized = torch.floor(
        (selected_points - lower) / extent * (voxel_resolution - 1)
    ).long().clamp(0, voxel_resolution - 1)
    code = (
        quantized[:, 0] * voxel_resolution * voxel_resolution
        + quantized[:, 1] * voxel_resolution
        + quantized[:, 2]
    )
    order = torch.argsort(code, stable=True)
    ordered_code = code[order]
    first = torch.ones_like(ordered_code, dtype=torch.bool)
    first[1:] = ordered_code[1:] != ordered_code[:-1]
    representatives = indices[order[first]]
    if representatives.numel() > maximum:
        choose = torch.linspace(
            0,
            representatives.numel() - 1,
            maximum,
            device=representatives.device,
        ).round().long()
        representatives = representatives[choose]
    return representatives


@torch.no_grad()
def ordered_multisurface_targets(
    teacher_xyz_normalized: torch.Tensor,
    teacher_scale_log_normalized: torch.Tensor,
    teacher_opacity: torch.Tensor,
    directions: torch.Tensor,
    slots: int,
    minimum_log_gap: float = 0.10,
) -> dict[str, torch.Tensor]:
    """Build permutation-free radial surface targets for Fibonacci directions.

    Teacher splats are first assigned to their closest canonical direction.
    Within every direction, radial samples are split only at meaningful gaps in
    log radius.  The most supported clusters are retained and then ordered by
    radius, so slot identities are stable across scenes and training steps.
    """

    if slots <= 0:
        raise ValueError("slots must be positive")
    direction_count = int(directions.shape[0])
    target_occupancy = directions.new_zeros(direction_count, slots)
    target_radius = directions.new_zeros(direction_count, slots)
    target_xyz = directions.new_zeros(direction_count, slots, 3)
    target_scale_log = directions.new_zeros(direction_count, slots)
    if teacher_xyz_normalized.numel() == 0:
        return {
            "occupancy": target_occupancy,
            "radius": target_radius,
            "xyz": target_xyz,
            "scale_log": target_scale_log,
            "assigned_direction": torch.empty(
                0, dtype=torch.long, device=directions.device
            ),
            "angular_error_degrees": directions.new_zeros(0),
        }

    radius = torch.linalg.vector_norm(teacher_xyz_normalized, dim=-1).clamp_min(1e-6)
    unit = teacher_xyz_normalized / radius[:, None]
    assigned_parts = []
    cosine_parts = []
    for start in range(0, len(unit), 4096):
        stop = min(start + 4096, len(unit))
        cosine = unit[start:stop] @ directions.T
        best_cosine, assigned = cosine.max(dim=-1)
        assigned_parts.append(assigned)
        cosine_parts.append(best_cosine)
    assigned_direction = torch.cat(assigned_parts)
    best_cosine = torch.cat(cosine_parts)
    angular_error_degrees = torch.rad2deg(
        torch.acos(best_cosine.clamp(-1.0, 1.0))
    )

    for direction_index in torch.unique(assigned_direction).tolist():
        member = torch.nonzero(
            assigned_direction == int(direction_index), as_tuple=False
        )[:, 0]
        member_log_radius = radius[member].log()
        order = torch.argsort(member_log_radius)
        member = member[order]
        sorted_log_radius = member_log_radius[order]
        if len(member) == 1:
            segments = [member]
        else:
            gaps = sorted_log_radius[1:] - sorted_log_radius[:-1]
            boundaries = torch.nonzero(
                gaps >= float(minimum_log_gap), as_tuple=False
            )[:, 0]
            starts = [0, *[int(value) + 1 for value in boundaries.tolist()]]
            stops = [*[int(value) + 1 for value in boundaries.tolist()], len(member)]
            segments = [member[start:stop] for start, stop in zip(starts, stops)]

        # Retain the strongest surfaces, then impose near-to-far slot order.
        ranked = sorted(
            segments,
            key=lambda indices: float(teacher_opacity[indices].sum()),
            reverse=True,
        )[:slots]
        ranked = sorted(ranked, key=lambda indices: float(radius[indices].mean()))
        for slot_index, indices in enumerate(ranked):
            weight = teacher_opacity[indices].clamp_min(1e-3)
            weight = weight / weight.sum().clamp_min(1e-6)
            target_occupancy[direction_index, slot_index] = 1.0
            target_radius[direction_index, slot_index] = torch.exp(
                (radius[indices].log() * weight).sum()
            )
            target_xyz[direction_index, slot_index] = (
                teacher_xyz_normalized[indices] * weight[:, None]
            ).sum(dim=0)
            target_scale_log[direction_index, slot_index] = (
                teacher_scale_log_normalized[indices] * weight
            ).sum()
    return {
        "occupancy": target_occupancy,
        "radius": target_radius,
        "xyz": target_xyz,
        "scale_log": target_scale_log,
        "assigned_direction": assigned_direction,
        "angular_error_degrees": angular_error_degrees,
    }


def ordered_parent_selector(
    raw_completion: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Select persistent ordered parents, excluding generative density children."""

    independent = raw_completion.get("is_independent")
    if independent is None:
        raise ValueError("ordered multisurface supervision requires independent slots")
    density_child = raw_completion.get("is_density_child")
    if density_child is not None:
        if density_child.shape != independent.shape:
            raise ValueError("density-child mask must match independent-slot mask")
        independent = independent & ~density_child
    return independent


def ordered_multisurface_loss(
    raw_completion: dict[str, torch.Tensor],
    frame,
    directions: torch.Tensor,
    slots: int,
    teacher_splats,
    condition_cameras: list,
    target_cameras: list,
    target_masks: torch.Tensor,
    similarity: dict[str, torch.Tensor],
    alignment_metrics: dict[str, float],
    render_size: int | tuple[int, int],
    maximum_teacher_points: int,
    device: torch.device,
    minimum_log_gap: float = 0.10,
    maximum_centre_alignment_error: float = 0.5,
    maximum_rotation_alignment_degrees: float = 25.0,
    occupancy_weight: float = 1.0,
    position_weight: float = 1.0,
    radius_weight: float = 1.0,
    scale_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Supervise ordered occupancy/radius slots from the missing teacher surface.

    Unlike a bidirectional set loss, every prediction has a persistent
    (direction, near-to-far slot) identity.  Only training-time foreground
    teachers are read; the returned loss has no inference-time dependency.
    """

    render_hw = (
        (int(render_size), int(render_size))
        if isinstance(render_size, int)
        else (int(render_size[0]), int(render_size[1]))
    )
    independent = ordered_parent_selector(raw_completion)
    predicted_xyz = raw_completion["xyz"][independent]
    predicted_scale = raw_completion["scale"][independent]
    predicted_occupancy = raw_completion.get(
        "proposal_occupancy_raw", raw_completion["proposal_occupancy"]
    )[independent]
    expected = int(directions.shape[0]) * int(slots)
    if predicted_xyz.shape[0] != expected:
        raise ValueError(
            f"expected {expected} independent proposals, got {predicted_xyz.shape[0]}"
        )

    with torch.no_grad():
        camera_visibility, rendered_alpha = projected_visibility(
            teacher_splats,
            condition_cameras + target_cameras,
            render_size,
            device,
        )
        condition_count = len(condition_cameras)
        teacher_target_alpha = rendered_alpha[condition_count:]
        teacher_target_mask = F.interpolate(
            target_masks[:, None].float().to(device),
            render_hw,
            mode="nearest",
        )[:, 0] >= 0.5
        teacher_prediction_mask = teacher_target_alpha >= 0.5
        intersection = (teacher_prediction_mask & teacher_target_mask).flatten(1).sum(1)
        union = (teacher_prediction_mask | teacher_target_mask).flatten(1).sum(1)
        alignment_iou = (intersection.float() / union.clamp_min(1).float()).mean()
        empty_view_rate = (
            teacher_target_alpha.flatten(1).mean(1) < 0.01
        ).float().mean()

        condition_visible = camera_visibility[:condition_count].any(dim=0)
        target_visible = camera_visibility[condition_count:].any(dim=0)
        complement_indices = torch.nonzero(
            target_visible & ~condition_visible, as_tuple=False
        )[:, 0]
        original_count = int(complement_indices.numel())
        complement_indices = deterministic_spatial_sample(
            teacher_splats.means.to(device),
            complement_indices,
            maximum_teacher_points,
        )

        scale = similarity["scale"].to(device)
        rotation = similarity["rotation"].to(device)
        translation = similarity["translation"].to(device)
        teacher_xyz = teacher_splats.means.to(device)[complement_indices]
        teacher_xyz = scale * (teacher_xyz @ rotation.T) + translation
        teacher_xyz_normalized = (
            teacher_xyz - frame.centre[None]
        ) / frame.radius.clamp_min(1e-6)
        finite = torch.isfinite(teacher_xyz_normalized).all(dim=1)
        finite &= teacher_xyz_normalized.abs().amax(dim=1) < 3.0
        complement_indices = complement_indices[finite]
        teacher_xyz_normalized = teacher_xyz_normalized[finite]
        teacher_scale_log = teacher_splats.scales.to(device)[
            complement_indices
        ].mean(dim=1)
        teacher_scale_log = (
            teacher_scale_log
            + torch.log(scale.abs().clamp_min(1e-8))
            - torch.log(frame.radius.clamp_min(1e-8))
        )
        teacher_opacity = torch.sigmoid(
            teacher_splats.opacities.to(device).flatten()[complement_indices]
        )

    zero = predicted_xyz.sum() * 0.0
    centre_alignment_error = float(
        alignment_metrics.get("condition_centre_alignment_error", float("inf"))
    )
    rotation_alignment_degrees = float(
        alignment_metrics.get("condition_rotation_alignment_deg", float("inf"))
    )
    canonical_alignment_failed = (
        not math.isfinite(centre_alignment_error)
        or not math.isfinite(rotation_alignment_degrees)
        or centre_alignment_error > float(maximum_centre_alignment_error)
        or rotation_alignment_degrees > float(maximum_rotation_alignment_degrees)
    )
    alignment_failed = (
        float(alignment_iou) < 0.5
        or float(empty_view_rate) > 0.5
        or canonical_alignment_failed
    )
    if teacher_xyz_normalized.shape[0] < 8 or alignment_failed:
        return zero, {
            "teacher_ordered_complement_count": float(original_count),
            "teacher_ordered_sampled_count": float(teacher_xyz_normalized.shape[0]),
            "teacher_ordered_occupied_directions": 0.0,
            "teacher_ordered_occupied_slots": 0.0,
            "teacher_ordered_angular_mean_deg": 0.0,
            "teacher_ordered_angular_p95_deg": 0.0,
            "teacher_ordered_occupancy_loss": 0.0,
            "teacher_ordered_position_loss": 0.0,
            "teacher_ordered_radius_loss": 0.0,
            "teacher_ordered_scale_loss": 0.0,
            "teacher_ordered_alignment_iou": float(alignment_iou),
            "teacher_ordered_centre_alignment_error": centre_alignment_error,
            "teacher_ordered_rotation_alignment_deg": rotation_alignment_degrees,
            "teacher_ordered_alignment_guard_failed": float(
                canonical_alignment_failed
            ),
            "teacher_ordered_empty_view_rate": float(empty_view_rate),
            "teacher_ordered_skipped": 1.0,
        }

    targets = ordered_multisurface_targets(
        teacher_xyz_normalized,
        teacher_scale_log,
        teacher_opacity,
        directions,
        slots,
        minimum_log_gap=minimum_log_gap,
    )
    target_occupancy = targets["occupancy"]
    predicted_occupancy = predicted_occupancy.reshape(len(directions), slots)
    probability = predicted_occupancy.clamp(1e-5, 1.0 - 1e-5)
    positive = target_occupancy > 0.5
    negative = ~positive
    occupancy_loss = probability.sum() * 0.0
    if positive.any():
        occupancy_loss = occupancy_loss + 0.5 * (-probability[positive].log()).mean()
    if negative.any():
        occupancy_loss = occupancy_loss + 0.5 * (
            -(1.0 - probability[negative]).log()
        ).mean()

    predicted_xyz_normalized = (
        predicted_xyz.reshape(len(directions), slots, 3) - frame.centre
    ) / frame.radius.clamp_min(1e-6)
    predicted_radius = torch.linalg.vector_norm(
        predicted_xyz_normalized, dim=-1
    ).clamp_min(1e-6)
    position_loss = F.smooth_l1_loss(
        predicted_xyz_normalized[positive], targets["xyz"][positive]
    )
    radius_loss = F.smooth_l1_loss(
        predicted_radius[positive].log(), targets["radius"][positive].log()
    )
    predicted_scale_log = torch.log(
        predicted_scale.reshape(len(directions), slots, 3).clamp_min(1e-8)
    ).mean(dim=-1) - torch.log(frame.radius.clamp_min(1e-8))
    scale_loss = F.smooth_l1_loss(
        predicted_scale_log[positive], targets["scale_log"][positive]
    )
    loss = (
        float(occupancy_weight) * occupancy_loss
        + float(position_weight) * position_loss
        + float(radius_weight) * radius_loss
        + float(scale_weight) * scale_loss
    )
    angular = targets["angular_error_degrees"]
    return loss, {
        "teacher_ordered_complement_count": float(original_count),
        "teacher_ordered_sampled_count": float(teacher_xyz_normalized.shape[0]),
        "teacher_ordered_occupied_directions": float(positive.any(dim=1).sum()),
        "teacher_ordered_occupied_slots": float(positive.sum()),
        "teacher_ordered_angular_mean_deg": float(angular.mean()),
        "teacher_ordered_angular_p95_deg": float(torch.quantile(angular, 0.95)),
        "teacher_ordered_occupancy_loss": float(occupancy_loss.detach()),
        "teacher_ordered_position_loss": float(position_loss.detach()),
        "teacher_ordered_radius_loss": float(radius_loss.detach()),
        "teacher_ordered_scale_loss": float(scale_loss.detach()),
        "teacher_ordered_alignment_iou": float(alignment_iou),
        "teacher_ordered_centre_alignment_error": centre_alignment_error,
        "teacher_ordered_rotation_alignment_deg": rotation_alignment_degrees,
        "teacher_ordered_alignment_guard_failed": 0.0,
        "teacher_ordered_empty_view_rate": float(empty_view_rate),
        "teacher_ordered_skipped": 0.0,
    }


def complement_set_loss(
    raw_completion: dict[str, torch.Tensor],
    frame,
    teacher_splats,
    condition_cameras: list,
    target_cameras: list,
    target_masks: torch.Tensor,
    similarity: dict[str, torch.Tensor],
    render_size: int,
    maximum_targets: int,
    device: torch.device,
    coverage_only: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Match object queries to the training-only teacher visibility complement."""

    with torch.no_grad():
        camera_visibility, rendered_alpha = projected_visibility(
            teacher_splats,
            condition_cameras + target_cameras,
            render_size,
            device,
        )
        condition_count = len(condition_cameras)
        teacher_target_alpha = rendered_alpha[condition_count:]
        teacher_target_mask = F.interpolate(
            target_masks[:, None].float().to(device),
            (render_size, render_size),
            mode="nearest",
        )[:, 0] >= 0.5
        teacher_prediction_mask = teacher_target_alpha >= 0.5
        intersection = (teacher_prediction_mask & teacher_target_mask).flatten(1).sum(1)
        union = (teacher_prediction_mask | teacher_target_mask).flatten(1).sum(1)
        alignment_iou = (intersection.float() / union.clamp_min(1).float()).mean()
        empty_view_rate = (
            teacher_target_alpha.flatten(1).mean(1) < 0.01
        ).float().mean()
        condition_visible = camera_visibility[:condition_count].any(dim=0)
        target_visible = camera_visibility[condition_count:].any(dim=0)
        complement_mask = target_visible & ~condition_visible
        complement_indices = torch.nonzero(complement_mask, as_tuple=False)[:, 0]
        original_count = int(complement_indices.numel())
        complement_indices = deterministic_spatial_sample(
            teacher_splats.means.to(device),
            complement_indices,
            maximum_targets,
        )

        scale = similarity["scale"].to(device)
        rotation = similarity["rotation"].to(device)
        translation = similarity["translation"].to(device)
        teacher_xyz = teacher_splats.means.to(device)[complement_indices]
        teacher_xyz = scale * (teacher_xyz @ rotation.T) + translation
        teacher_xyz_normalized = (
            teacher_xyz - frame.centre[None]
        ) / frame.radius.clamp_min(1e-6)
        finite = torch.isfinite(teacher_xyz_normalized).all(dim=1)
        # Reject only gross coordinate mismatches; normal object support is
        # close to the unit-radius frame and can legitimately exceed 1.
        finite &= teacher_xyz_normalized.abs().amax(dim=1) < 3.0
        complement_indices = complement_indices[finite]
        teacher_xyz_normalized = teacher_xyz_normalized[finite]

    object_selector = raw_completion["branch_id"] == 0
    predicted_xyz = raw_completion["xyz"][object_selector]
    predicted_xyz_normalized = (
        predicted_xyz - frame.centre[None]
    ) / frame.radius.clamp_min(1e-6)
    zero = predicted_xyz_normalized.sum() * 0.0
    alignment_failed = float(alignment_iou) < 0.5 or float(empty_view_rate) > 0.5
    if teacher_xyz_normalized.shape[0] < 8 or alignment_failed:
        return zero, {
            "teacher_3d_complement_count": float(original_count),
            "teacher_3d_sampled_count": float(teacher_xyz_normalized.shape[0]),
            "teacher_3d_condition_visible": float(condition_visible.float().mean()),
            "teacher_3d_target_visible": float(target_visible.float().mean()),
            "teacher_3d_position_loss": 0.0,
            "teacher_3d_scale_loss": 0.0,
            "teacher_3d_opacity_loss": 0.0,
            "teacher_3d_coverage_only": float(bool(coverage_only)),
            "teacher_3d_alignment_iou": float(alignment_iou),
            "teacher_3d_empty_view_rate": float(empty_view_rate),
            "teacher_3d_skipped": 1.0,
        }

    distances = torch.cdist(predicted_xyz_normalized, teacher_xyz_normalized)
    predicted_to_teacher, nearest_teacher = distances.min(dim=1)
    teacher_to_predicted = distances.min(dim=0).values
    position_loss = teacher_to_predicted.mean() + 0.25 * predicted_to_teacher.mean()

    teacher_scale_log = teacher_splats.scales.to(device)[complement_indices].mean(dim=1)
    teacher_scale_log = (
        teacher_scale_log
        + torch.log(scale.abs().clamp_min(1e-8))
        - torch.log(frame.radius.clamp_min(1e-8))
    )
    predicted_scale_log = torch.log(
        raw_completion["scale"][object_selector].clamp_min(1e-8)
    ).mean(dim=1) - torch.log(frame.radius.clamp_min(1e-8))
    scale_loss = F.smooth_l1_loss(
        predicted_scale_log,
        teacher_scale_log[nearest_teacher],
    )

    teacher_opacity = torch.sigmoid(
        teacher_splats.opacities.to(device).flatten()[complement_indices]
    )
    predicted_opacity = raw_completion["opacity"][object_selector].flatten()
    opacity_loss = F.smooth_l1_loss(
        predicted_opacity,
        teacher_opacity[nearest_teacher],
    )
    if coverage_only:
        # Coverage-only distillation asks that every missing teacher surface
        # point has a nearby query, but does not drag every query into the
        # sparse teacher subset or overwrite image-learned scale/opacity.
        loss = teacher_to_predicted.mean()
    else:
        loss = position_loss + 0.10 * scale_loss + 0.05 * opacity_loss
    return loss, {
        "teacher_3d_complement_count": float(original_count),
        "teacher_3d_sampled_count": float(teacher_xyz_normalized.shape[0]),
        "teacher_3d_condition_visible": float(condition_visible.float().mean()),
        "teacher_3d_target_visible": float(target_visible.float().mean()),
        "teacher_3d_position_loss": float(position_loss.detach()),
        "teacher_3d_scale_loss": float(scale_loss.detach()),
        "teacher_3d_opacity_loss": float(opacity_loss.detach()),
        "teacher_3d_coverage_only": float(bool(coverage_only)),
        "teacher_3d_alignment_iou": float(alignment_iou),
        "teacher_3d_empty_view_rate": float(empty_view_rate),
        "teacher_3d_skipped": 0.0,
    }
