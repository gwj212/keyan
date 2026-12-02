"""Unified Gaussian field for object-surface and in-frustum background completion.

The field uses one VGGT-token memory, one attention block, and one parameter
decoder for two proposal families:

* object proposals cover the unobserved part of an object-centred 360 sphere;
* background proposals lie behind VGGT surfaces along real input-camera rays.

Ground-truth masks are intentionally absent from this module.  They may be
used by the training script for losses and reporting, never for proposals or
visibility gating.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from completion_head import ObjectFrame, fibonacci_sphere
except ModuleNotFoundError:  # package import used by CPU contract tests
    from .completion_head import ObjectFrame, fibonacci_sphere


def _robust_unit(value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(value)
    for index in range(value.shape[0]):
        selected = value[index][valid[index]]
        if not selected.numel():
            continue
        low = torch.quantile(selected, 0.10)
        high = torch.quantile(selected, 0.90)
        result[index] = ((value[index] - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
    return result


def _straight_through_topk(
    score: torch.Tensor, budget: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a hard fixed-budget mask with a soft straight-through gradient."""

    flat = score.reshape(-1)
    if budget <= 0 or budget >= flat.numel():
        hard = torch.ones_like(flat)
    else:
        selected = torch.topk(flat.detach(), k=int(budget), sorted=False).indices
        hard = torch.zeros_like(flat)
        hard[selected] = 1.0
    # Forward is exactly binary/fixed budget. Backward follows the bounded
    # occupancy score so unselected proposals can still compete later.
    soft = flat.clamp(0.0, 1.0)
    selection = hard + soft - soft.detach()
    return selection.reshape_as(score), hard.sum()


def build_frustum_background_support(
    prediction: dict,
    foreground_probability: torch.Tensor,
    valid_masks: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    frame: ObjectFrame,
    count: int,
    camera_hw: tuple[int, int] = (518, 518),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create fixed-cardinality background anchors inside real input frusta.

    Half the anchors are sampled behind foreground/occlusion rays and half
    behind reliable context rays.  This covers the background hidden by the
    object as well as disocclusion regions close to observed background.  The
    support depends only on frozen VGGT predictions and real camera geometry.
    """

    depth = prediction["depth"][0, : len(extrinsics)].float().clone()
    confidence = prediction["depth_conf"][0, : len(extrinsics)].float().clone()
    while depth.ndim > 3 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    while confidence.ndim > 3 and confidence.shape[-1] == 1:
        confidence = confidence.squeeze(-1)
    if depth.ndim != 3 or confidence.ndim != 3:
        raise ValueError(f"unexpected depth/confidence: {depth.shape}, {confidence.shape}")
    views, height, width = depth.shape
    foreground = F.interpolate(
        foreground_probability[:, None].float(), (height, width),
        mode="bilinear", align_corners=False,
    )[:, 0]
    valid = F.interpolate(
        valid_masks[:views, None].float().to(depth.device), (height, width), mode="nearest"
    )[:, 0] > 0.5
    finite = valid & torch.isfinite(depth) & (depth > 1e-4)
    confidence_score = _robust_unit(torch.log1p(confidence.clamp_min(0)), finite)

    # A regular grid keeps the proposal geometry reproducible and avoids
    # making proposal selection itself a learned/oracle component.
    target_per_stratum = max(1, count // 2)
    stride = max(1, int(math.sqrt(max(views * height * width / (4 * count), 1.0))))
    yy = torch.arange(stride // 2, height, stride, device=depth.device)
    xx = torch.arange(stride // 2, width, stride, device=depth.device)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    grid_y = grid_y.flatten()
    grid_x = grid_x.flatten()

    candidates = []
    for view in range(views):
        good = finite[view, grid_y, grid_x]
        if not good.any():
            continue
        y = grid_y[good]
        x = grid_x[good]
        fg = foreground[view, y, x]
        conf = confidence_score[view, y, x]
        candidates.append((
            torch.full_like(x, view), y, x,
            fg * (0.25 + 0.75 * conf),
            (1.0 - fg) * (0.25 + 0.75 * conf),
        ))
    if not candidates:
        raise RuntimeError("no valid VGGT rays for background support")
    view_index, y, x, occlusion_score, context_score = [
        torch.cat(values) for values in zip(*candidates)
    ]

    def take(score: torch.Tensor, amount: int) -> torch.Tensor:
        amount = max(1, amount)
        order = torch.argsort(score, descending=True)
        if len(order) >= amount:
            # Spread selection over the ranked pool instead of concentrating
            # all anchors around one high-confidence patch.
            pool = order[: min(len(order), max(amount * 4, amount))]
            pick = torch.linspace(0, len(pool) - 1, amount, device=score.device).long()
            return pool[pick]
        repeats = math.ceil(amount / max(len(order), 1))
        return order.repeat(repeats)[:amount]

    indices = torch.cat((
        take(occlusion_score, target_per_stratum),
        take(context_score, count - target_per_stratum),
    ))[:count]
    view_index, y, x = view_index[indices], y[indices], x[indices]
    source_depth = depth[view_index, y, x]
    # Multiple distances turn a 2-D occlusion ray into a small, bounded 3-D
    # support.  Every anchor is behind the surface measured by VGGT.
    depth_multipliers = source_depth.new_tensor((1.08, 1.22, 1.45, 1.75))
    multiplier = depth_multipliers[torch.arange(len(indices), device=depth.device) % 4]
    z = source_depth * multiplier

    # Map depth-grid samples back to the camera canvas. This supports both the
    # original square path and native rectangular VGGT inputs.
    camera_height, camera_width = int(camera_hw[0]), int(camera_hw[1])
    u = x.float() * (camera_width - 1) / max(width - 1, 1)
    v = y.float() * (camera_height - 1) / max(height - 1, 1)
    intrinsic = intrinsics[view_index]
    camera = torch.stack((
        (u - intrinsic[:, 0, 2]) / intrinsic[:, 0, 0].clamp_min(1e-6) * z,
        (v - intrinsic[:, 1, 2]) / intrinsic[:, 1, 1].clamp_min(1e-6) * z,
        z,
    ), dim=-1)
    rotation = extrinsics[view_index, :3, :3]
    translation = extrinsics[view_index, :3, 3]
    world = torch.einsum("nij,nj->ni", rotation.transpose(1, 2), camera - translation)

    pixel_footprint = z / intrinsic[:, 0, 0].clamp_min(1e-6) * max(stride, 2)
    floor = frame.radius * 0.002
    base_scale = pixel_footprint.clamp(min=floor, max=frame.radius * 0.08)
    return world, base_scale


class VisibilityComplementGaussianField(nn.Module):
    """One shared token decoder for object and background Gaussian proposals."""

    def __init__(
        self,
        token_dim: int = 2048,
        query_dim: int = 128,
        object_query_count: int = 2048,
        background_query_count: int = 2048,
        memory_side: int = 8,
        adaptive_children_per_parent: int = 0,
        adaptive_opacity_gain: bool = False,
        adaptive_child_offset_radius_ratio: float = 0.0,
        learn_child_visibility_power: bool = False,
        child_visibility_power_init: float = 2.0,
        adaptive_child_anchor_radius: bool = False,
        child_anchor_radius_min_ratio: float = 0.002,
        object_child_anchor_radius_max_ratio: float = 0.12,
        background_child_anchor_radius_max_ratio: float = 0.04,
        learn_anchor_k_scale: bool = False,
        independent_directional_slots: int = 0,
        independent_radial_min_ratio: float = 0.03,
        independent_radial_max_ratio: float = 3.0,
        independent_local_bound_ratio: float = 0.15,
        independent_use_foreground_gauge: bool = False,
        independent_log_residual_bound: float = 0.30,
        independent_visibility_power: float = 1.0,
        independent_topk_budget: int = 0,
        generative_latent_dim: int = 0,
        generative_latent_scale: float = 0.25,
        teacher_geometry_descriptor_dim: int = 0,
        generative_directional_geometry: bool = False,
        generative_density_children_per_slot: int = 0,
        generative_density_radius_ratio: float = 0.04,
        generative_density_topk_budget: int = 0,
        joint_view_gauge_correction: bool = False,
        joint_gauge_scale_bound: float = 0.12,
        joint_gauge_rotation_bound_degrees: float = 12.0,
        joint_gauge_translation_bound_ratio: float = 0.12,
        joint_patch_depth_correction: bool = False,
        joint_patch_log_depth_bound: float = 0.25,
    ) -> None:
        super().__init__()
        self.object_query_count = int(object_query_count)
        self.background_query_count = int(background_query_count)
        self.query_count = self.object_query_count + self.background_query_count
        self.memory_side = int(memory_side)
        self.adaptive_children_per_parent = int(adaptive_children_per_parent)
        self.adaptive_opacity_gain = bool(adaptive_opacity_gain)
        self.adaptive_child_offset_radius_ratio = float(
            adaptive_child_offset_radius_ratio
        )
        self.learn_child_visibility_power = bool(learn_child_visibility_power)
        self.adaptive_child_anchor_radius = bool(adaptive_child_anchor_radius)
        self.child_anchor_radius_min_ratio = float(child_anchor_radius_min_ratio)
        self.object_child_anchor_radius_max_ratio = float(
            object_child_anchor_radius_max_ratio
        )
        self.background_child_anchor_radius_max_ratio = float(
            background_child_anchor_radius_max_ratio
        )
        self.learn_anchor_k_scale = bool(learn_anchor_k_scale)
        self.independent_directional_slots = int(independent_directional_slots)
        self.independent_radial_min_ratio = float(independent_radial_min_ratio)
        self.independent_radial_max_ratio = float(independent_radial_max_ratio)
        self.independent_local_bound_ratio = float(independent_local_bound_ratio)
        self.independent_use_foreground_gauge = bool(
            independent_use_foreground_gauge
        )
        self.independent_log_residual_bound = float(
            independent_log_residual_bound
        )
        self.independent_visibility_power = float(independent_visibility_power)
        self.independent_topk_budget = int(independent_topk_budget)
        self.generative_latent_dim = int(generative_latent_dim)
        self.generative_latent_scale = float(generative_latent_scale)
        self.teacher_geometry_descriptor_dim = int(
            teacher_geometry_descriptor_dim
        )
        self.generative_directional_geometry = bool(
            generative_directional_geometry
        )
        self.generative_density_children_per_slot = int(
            generative_density_children_per_slot
        )
        self.generative_density_radius_ratio = float(
            generative_density_radius_ratio
        )
        self.generative_density_topk_budget = int(
            generative_density_topk_budget
        )
        self.joint_view_gauge_correction = bool(joint_view_gauge_correction)
        self.joint_gauge_scale_bound = float(joint_gauge_scale_bound)
        self.joint_gauge_rotation_bound_radians = math.radians(
            float(joint_gauge_rotation_bound_degrees)
        )
        self.joint_gauge_translation_bound_ratio = float(
            joint_gauge_translation_bound_ratio
        )
        self.joint_patch_depth_correction = bool(joint_patch_depth_correction)
        self.joint_patch_log_depth_bound = float(joint_patch_log_depth_bound)
        if self.independent_visibility_power < 1.0:
            raise ValueError("independent_visibility_power must be at least one")
        if self.independent_directional_slots < 0:
            raise ValueError("independent_directional_slots must be non-negative")
        if self.independent_topk_budget < 0:
            raise ValueError("independent_topk_budget must be non-negative")
        if self.generative_density_topk_budget < 0:
            raise ValueError("generative_density_topk_budget must be non-negative")
        if self.generative_latent_dim < 0:
            raise ValueError("generative_latent_dim must be non-negative")
        if self.teacher_geometry_descriptor_dim < 0:
            raise ValueError(
                "teacher_geometry_descriptor_dim must be non-negative"
            )
        if (
            self.teacher_geometry_descriptor_dim > 0
            and self.generative_latent_dim <= 0
        ):
            raise ValueError(
                "Teacher geometry encoder requires a generative latent"
            )
        if self.generative_density_children_per_slot < 0:
            raise ValueError(
                "generative_density_children_per_slot must be non-negative"
            )
        if (
            self.generative_latent_dim > 0
            or self.generative_density_children_per_slot > 0
        ) and self.independent_directional_slots <= 0:
            raise ValueError(
                "generative latent/density growth requires independent directional slots"
            )
        if not (
            0.0 < self.independent_radial_min_ratio
            < self.independent_radial_max_ratio
        ):
            raise ValueError("independent radial bounds must be positive and ordered")
        self.memory_projection = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, query_dim))
        self.queries = nn.Parameter(torch.randn(self.query_count, query_dim) * 0.02)
        self.type_embedding = nn.Embedding(2, query_dim)
        self.position_projection = nn.Sequential(
            nn.Linear(4, query_dim), nn.GELU(), nn.Linear(query_dim, query_dim)
        )
        self.context_projection = nn.Linear(query_dim, query_dim)
        self.attention = nn.MultiheadAttention(query_dim, 4, batch_first=True)
        self.norm = nn.LayerNorm(query_dim)
        self.decoder = nn.Sequential(
            nn.Linear(query_dim, query_dim), nn.GELU(), nn.Linear(query_dim, 15)
        )
        if self.joint_view_gauge_correction:
            # The same per-view memory used by the completion queries predicts
            # a bounded Sim(3) residual for every source Gaussian set.  The
            # residuals are zero-centred across views, so the decoder may
            # remove relative gauge disagreement without moving the whole
            # reconstruction into an arbitrary new world frame.
            self.joint_view_gauge_head = nn.Sequential(
                nn.LayerNorm(query_dim),
                nn.Linear(query_dim, query_dim),
                nn.GELU(),
                nn.Linear(query_dim, 7),
            )
            nn.init.normal_(self.joint_view_gauge_head[-1].weight, std=1e-5)
            nn.init.zeros_(self.joint_view_gauge_head[-1].bias)
        else:
            self.joint_view_gauge_head = None
        if self.joint_patch_depth_correction:
            # A ray-depth residual keeps a source Gaussian on the same input
            # pixel ray while moving it in 3-D.  Unlike one Sim(3) per view,
            # this can correct spatially varying depth bias without destroying
            # the source-view reprojection.
            self.joint_patch_depth_head = nn.Sequential(
                nn.LayerNorm(query_dim),
                nn.Linear(query_dim, query_dim),
                nn.GELU(),
                nn.Linear(query_dim, 1),
            )
            nn.init.normal_(self.joint_patch_depth_head[-1].weight, std=1e-5)
            nn.init.zeros_(self.joint_patch_depth_head[-1].bias)
        else:
            self.joint_patch_depth_head = None
        self.register_buffer(
            "object_directions", fibonacci_sphere(self.object_query_count), persistent=True
        )
        if self.generative_latent_dim > 0:
            # The condition-only prior is the inference path.  During training,
            # a posterior additionally observes held-out target-view tokens and
            # is distilled into the prior with a conditional-VAE KL term.
            self.generative_prior_head = nn.Sequential(
                nn.LayerNorm(query_dim),
                nn.Linear(query_dim, 2 * self.generative_latent_dim),
            )
            self.generative_posterior_head = nn.Sequential(
                nn.LayerNorm(2 * query_dim),
                nn.Linear(2 * query_dim, 2 * self.generative_latent_dim),
            )
            self.generative_latent_projection = nn.Linear(
                self.generative_latent_dim, query_dim
            )
            if self.teacher_geometry_descriptor_dim > 0:
                self.generative_teacher_encoder = nn.Sequential(
                    nn.LayerNorm(self.teacher_geometry_descriptor_dim),
                    nn.Linear(self.teacher_geometry_descriptor_dim, query_dim),
                    nn.GELU(),
                    nn.Linear(query_dim, self.generative_latent_dim),
                    nn.Tanh(),
                )
            nn.init.normal_(self.generative_prior_head[-1].weight, std=1e-3)
            nn.init.zeros_(self.generative_prior_head[-1].bias)
            nn.init.normal_(self.generative_posterior_head[-1].weight, std=1e-3)
            nn.init.zeros_(self.generative_posterior_head[-1].bias)
            nn.init.normal_(self.generative_latent_projection.weight, std=1e-2)
            nn.init.zeros_(self.generative_latent_projection.bias)
            if self.teacher_geometry_descriptor_dim > 0:
                nn.init.normal_(self.generative_teacher_encoder[-2].weight, std=1e-2)
                nn.init.zeros_(self.generative_teacher_encoder[-2].bias)
        if self.generative_directional_geometry:
            self.generative_directional_head = nn.Sequential(
                nn.LayerNorm(query_dim),
                nn.Linear(query_dim, 2),
            )
            self.generative_directional_projection = nn.Linear(2, query_dim)
            nn.init.normal_(self.generative_directional_head[-1].weight, std=1e-3)
            nn.init.zeros_(self.generative_directional_head[-1].bias)
            nn.init.normal_(
                self.generative_directional_projection.weight, std=1e-2
            )
            nn.init.zeros_(self.generative_directional_projection.bias)
        if self.independent_directional_slots > 0:
            # These proposals share only the directional token features with
            # the base object field.  Their 3-D positions are decoded directly
            # from a broad log-radius interval and are never offsets from the
            # (possibly wrong) base/child Gaussian centres.
            self.independent_proposal_head = nn.Sequential(
                nn.Linear(query_dim, query_dim // 2),
                nn.GELU(),
                nn.Linear(query_dim // 2, self.independent_directional_slots * 11),
            )
            nn.init.normal_(self.independent_proposal_head[-1].weight, std=1e-4)
            nn.init.zeros_(self.independent_proposal_head[-1].bias)
            with torch.no_grad():
                bias = self.independent_proposal_head[-1].bias.view(
                    self.independent_directional_slots, 11
                )
                # Start near 0.8 of the predicted foreground radius, spread
                # multiple slots in log-radius, and keep occupancy conservative.
                if not self.independent_use_foreground_gauge:
                    target = torch.linspace(
                        0.65,
                        0.95,
                        self.independent_directional_slots,
                        dtype=bias.dtype,
                        device=bias.device,
                    )
                    fraction = (
                        (target.log() - math.log(self.independent_radial_min_ratio))
                        / math.log(
                            self.independent_radial_max_ratio
                            / self.independent_radial_min_ratio
                        )
                    ).clamp(1e-4, 1.0 - 1e-4)
                    bias[:, 0] = torch.logit(fraction)
                bias[:, 4:7] = 0.25
                bias[:, 7] = -3.0
            if self.generative_density_children_per_slot > 0:
                density_parameters = (
                    self.independent_directional_slots
                    * self.generative_density_children_per_slot
                    * 10
                )
                self.generative_density_head = nn.Sequential(
                    nn.Linear(query_dim, query_dim // 2),
                    nn.GELU(),
                    nn.Linear(query_dim // 2, density_parameters),
                )
                nn.init.normal_(self.generative_density_head[-1].weight, std=1e-4)
                nn.init.zeros_(self.generative_density_head[-1].bias)
                with torch.no_grad():
                    density_bias = self.generative_density_head[-1].bias.view(
                        self.independent_directional_slots,
                        self.generative_density_children_per_slot,
                        10,
                    )
                    # Growth begins close to a no-op.  Image reconstruction and
                    # visibility-conditioned gradients decide where density is
                    # useful instead of globally enabling every child.
                    density_bias[..., 6] = -3.0
        if self.adaptive_children_per_parent > 0:
            self.split_head = nn.Sequential(
                nn.Linear(query_dim, query_dim // 2),
                nn.GELU(),
                nn.Linear(query_dim // 2, self.adaptive_children_per_parent * 10),
            )
            self.register_buffer(
                "child_directions",
                fibonacci_sphere(self.adaptive_children_per_parent),
                persistent=True,
            )
            nn.init.normal_(self.split_head[-1].weight, std=1e-4)
            nn.init.zeros_(self.split_head[-1].bias)
            with torch.no_grad():
                child_bias = self.split_head[-1].bias.view(
                    self.adaptive_children_per_parent, 10
                )
                # Children start as a conservative, differentiable refinement
                # instead of immediately overwriting the warm-started field.
                child_bias[:, 6] = -2.2
            if self.learn_child_visibility_power:
                # The exponent is learned rather than hand-tuned.  Values
                # above one suppress children near condition-view surfaces
                # while leaving genuinely missing support (gate~=1) intact.
                initial_power = max(1.0, min(float(child_visibility_power_init), 8.0))
                self.child_visibility_log_power = nn.Parameter(
                    torch.tensor(math.log(initial_power), dtype=torch.float32)
                )
            if self.adaptive_child_anchor_radius:
                self.anchor_radius_head = nn.Linear(
                    query_dim, self.adaptive_children_per_parent
                )
                nn.init.normal_(self.anchor_radius_head.weight, std=1e-4)
                # Start close to the old local clone scale and let each
                # proposal/scene learn whether it needs a wider residual move.
                nn.init.constant_(self.anchor_radius_head.bias, -1.75)
                if self.learn_anchor_k_scale:
                    self.anchor_k_log_scale = nn.Parameter(torch.zeros(4))
        if self.adaptive_opacity_gain:
            self.opacity_gain_head = nn.Sequential(
                nn.Linear(query_dim, query_dim // 2),
                nn.GELU(),
                nn.Linear(query_dim // 2, 1),
            )
            nn.init.normal_(self.opacity_gain_head[-1].weight, std=1e-4)
            nn.init.zeros_(self.opacity_gain_head[-1].bias)
        nn.init.normal_(self.decoder[-1].weight, std=1e-4)
        nn.init.zeros_(self.decoder[-1].bias)
        with torch.no_grad():
            self.decoder[-1].bias[4:7] = 0.25
            self.decoder[-1].bias[11] = -3.0

    def load_object_warm_start(self, checkpoint: dict) -> list[str]:
        """Load compatible P3 object-head weights without hiding new parameters."""

        source = checkpoint.get("head", checkpoint)
        own = self.state_dict()
        loaded = []
        for name, value in source.items():
            if name == "queries":
                count = min(self.object_query_count, value.shape[0])
                with torch.no_grad():
                    self.queries[:count].copy_(value[:count])
                loaded.append(f"queries[:{count}]")
            elif name == "directions":
                continue
            elif name in own and own[name].shape == value.shape:
                own[name].copy_(value)
                loaded.append(name)
        self.load_state_dict(own)
        return loaded

    def _pool_memory_views(
        self,
        tokens: torch.Tensor,
        token_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        batch, views, patches, channels = tokens.shape
        if token_hw is None:
            side = int(round(math.sqrt(patches)))
            token_height, token_width = side, side
        else:
            token_height, token_width = int(token_hw[0]), int(token_hw[1])
        if token_height * token_width != patches:
            raise ValueError(
                f"patch grid {token_height}x{token_width} does not match {patches} tokens"
            )
        value = tokens.float().reshape(
            batch * views, token_height, token_width, channels
        ).permute(0, 3, 1, 2)
        value = F.adaptive_avg_pool2d(value, (self.memory_side, self.memory_side))
        value = self.memory_projection(value.flatten(2).transpose(1, 2))
        return value.reshape(batch, views, self.memory_side**2, -1)

    def _pool_memory(
        self,
        tokens: torch.Tensor,
        token_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        value = self._pool_memory_views(tokens, token_hw=token_hw)
        return value.reshape(value.shape[0], -1, value.shape[-1])

    def predict_joint_view_gauge(
        self,
        tokens: torch.Tensor,
        token_hw: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict bounded relative Sim(3) corrections for source views.

        A single view has no relative gauge to correct and therefore receives
        the exact identity transform.  For K>1 the raw residuals are centred
        over the view dimension before bounding.  This removes the global
        gauge null space and makes the correction identifiable from merged
        input-view rendering losses.
        """

        batch, views = tokens.shape[:2]
        zeros = tokens.new_zeros(batch, views)
        if self.joint_view_gauge_head is None or views <= 1:
            return {
                "log_scale": zeros,
                "axis_angle": tokens.new_zeros(batch, views, 3),
                "translation_ratio": tokens.new_zeros(batch, views, 3),
            }
        memory = self._pool_memory_views(tokens, token_hw=token_hw)
        raw = self.joint_view_gauge_head(memory.mean(dim=2))
        raw = raw - raw.mean(dim=1, keepdim=True)

        log_scale = self.joint_gauge_scale_bound * torch.tanh(raw[..., 0])
        raw_axis = raw[..., 1:4]
        raw_norm = torch.linalg.vector_norm(raw_axis, dim=-1, keepdim=True)
        axis = raw_axis / raw_norm.clamp_min(1e-8)
        angle = self.joint_gauge_rotation_bound_radians * torch.tanh(raw_norm)
        axis_angle = axis * angle
        translation_ratio = self.joint_gauge_translation_bound_ratio * torch.tanh(
            raw[..., 4:7]
        )
        return {
            "log_scale": log_scale,
            "axis_angle": axis_angle,
            "translation_ratio": translation_ratio,
        }

    def predict_joint_patch_depth(
        self,
        tokens: torch.Tensor,
        token_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Predict a smooth per-patch log-depth residual for each source view."""

        batch, views, patches, _ = tokens.shape
        token_height, token_width = int(token_hw[0]), int(token_hw[1])
        if token_height * token_width != patches:
            raise ValueError(
                f"patch grid {token_height}x{token_width} does not match {patches}"
            )
        if self.joint_patch_depth_head is None or views <= 1:
            value = tokens.new_zeros(batch, views, token_height, token_width)
            return {"log_depth_scale": value}
        # Reuse the exact token projection consumed by missing-surface queries;
        # only the scalar ray-depth decoder is new.
        projected = self.memory_projection(tokens.float())
        raw = self.joint_patch_depth_head(projected)[..., 0]
        raw = raw.reshape(batch, views, token_height, token_width)
        # Remove the global scale null mode but retain local/view differences.
        raw = raw - raw.mean(dim=(1, 2, 3), keepdim=True)
        return {
            "log_depth_scale": self.joint_patch_log_depth_bound * torch.tanh(raw)
        }

    def encode_teacher_geometry(
        self, descriptor: torch.Tensor
    ) -> torch.Tensor:
        """Compress a training-only high-resolution Teacher descriptor."""

        if self.teacher_geometry_descriptor_dim <= 0:
            if descriptor.shape != (self.generative_latent_dim,):
                raise ValueError(
                    "Without a Teacher encoder, descriptor and latent sizes "
                    f"must match; got {tuple(descriptor.shape)} and "
                    f"{self.generative_latent_dim}"
                )
            return descriptor
        if descriptor.shape != (self.teacher_geometry_descriptor_dim,):
            raise ValueError(
                "Teacher descriptor must have shape "
                f"({self.teacher_geometry_descriptor_dim},), got "
                f"{tuple(descriptor.shape)}"
            )
        return self.generative_teacher_encoder(descriptor[None])[0]

    def forward(
        self,
        tokens: torch.Tensor,
        frame: ObjectFrame,
        background_xyz: torch.Tensor,
        background_base_scale: torch.Tensor,
        object_radial_gauge: torch.Tensor | None = None,
        posterior_tokens: torch.Tensor | None = None,
        sample_latent: bool = False,
        force_prior: bool = False,
        latent_override: torch.Tensor | None = None,
        latent_object_only: bool = False,
        directional_geometry_override: torch.Tensor | None = None,
        token_hw: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        if tokens.shape[0] != 1:
            raise ValueError("visibility-complement pilot currently supports batch size one")
        if background_xyz.shape != (self.background_query_count, 3):
            raise ValueError(
                f"background_xyz must be {(self.background_query_count, 3)}, got {background_xyz.shape}"
            )
        memory = self._pool_memory(tokens, token_hw=token_hw)
        context = self.context_projection(memory.mean(dim=1, keepdim=True))
        object_anchor = frame.centre[None] + frame.radius * self.object_directions
        anchors = torch.cat((object_anchor, background_xyz), dim=0)
        relative = (anchors - frame.centre[None]) / frame.radius.clamp_min(1e-6)
        object_scale = frame.base_scale.mean().expand(self.object_query_count)
        proposal_scale = torch.cat((object_scale, background_base_scale), dim=0)
        position = torch.cat((relative, torch.log1p(proposal_scale[:, None] / frame.radius)), dim=1)
        types = torch.cat((
            torch.zeros(self.object_query_count, dtype=torch.long, device=tokens.device),
            torch.ones(self.background_query_count, dtype=torch.long, device=tokens.device),
        ))
        query = (
            self.queries.unsqueeze(0) + context
            + self.type_embedding(types).unsqueeze(0)
            + self.position_projection(position).unsqueeze(0)
        )
        attended, _ = self.attention(query, memory, memory, need_weights=False)
        features = self.norm(query + attended)[0]
        latent_metrics = {}
        if self.generative_latent_dim > 0:
            condition_context = memory.mean(dim=1)
            prior_parameters = self.generative_prior_head(condition_context)
            prior_mu, prior_logvar = prior_parameters.chunk(2, dim=-1)
            prior_logvar = prior_logvar.clamp(-6.0, 4.0)
            posterior_mu, posterior_logvar = prior_mu, prior_logvar
            use_posterior = posterior_tokens is not None and not force_prior
            if posterior_tokens is not None:
                posterior_memory = self._pool_memory(
                    posterior_tokens, token_hw=token_hw
                )
                posterior_context = posterior_memory.mean(dim=1)
                posterior_parameters = self.generative_posterior_head(
                    torch.cat((condition_context, posterior_context), dim=-1)
                )
                posterior_mu, posterior_logvar = posterior_parameters.chunk(2, dim=-1)
                posterior_logvar = posterior_logvar.clamp(-6.0, 4.0)
            source_mu = posterior_mu if use_posterior else prior_mu
            source_logvar = posterior_logvar if use_posterior else prior_logvar
            if latent_override is not None:
                if latent_override.shape == (self.generative_latent_dim,):
                    latent = latent_override[None]
                elif latent_override.shape == (1, self.generative_latent_dim):
                    latent = latent_override
                else:
                    raise ValueError(
                        "latent_override must have shape "
                        f"({self.generative_latent_dim},) or "
                        f"(1, {self.generative_latent_dim}), got "
                        f"{tuple(latent_override.shape)}"
                    )
            else:
                latent = source_mu
            if sample_latent and latent_override is None:
                latent = latent + torch.randn_like(latent) * torch.exp(
                    0.5 * source_logvar
                )
            latent = latent * self.generative_latent_scale
            latent_feature = self.generative_latent_projection(latent)[0]
            if latent_object_only:
                features = torch.cat((
                    features[: self.object_query_count] + latent_feature,
                    features[self.object_query_count :],
                ))
            else:
                features = features + latent_feature
            if posterior_tokens is not None:
                latent_kl = 0.5 * (
                    prior_logvar
                    - posterior_logvar
                    + (
                        posterior_logvar.exp()
                        + (posterior_mu - prior_mu).square()
                    )
                    / prior_logvar.exp().clamp_min(1e-6)
                    - 1.0
                ).mean()
            else:
                latent_kl = prior_mu.new_zeros(())
            latent_metrics = {
                "generative_latent_kl": latent_kl,
                "generative_prior_std": torch.exp(0.5 * prior_logvar).mean(),
                "generative_posterior_std": torch.exp(
                    0.5 * posterior_logvar
                ).mean(),
                "generative_latent_abs_mean": latent.abs().mean(),
                "generative_used_posterior": prior_mu.new_tensor(
                    float(use_posterior)
                ),
                "generative_used_latent_override": prior_mu.new_tensor(
                    float(latent_override is not None)
                ),
                # Training-only Teacher geometry can supervise the
                # condition-only prior directly.  These vectors are carried
                # through the completion dictionary but are never consumed by
                # the renderer or required at inference time.
                "generative_prior_mu": prior_mu[0],
                "generative_posterior_mu": posterior_mu[0],
            }
        if self.generative_directional_geometry:
            directional_parameters = self.generative_directional_head(
                features[: self.object_query_count]
            )
            directional_prior = torch.stack((
                torch.sigmoid(directional_parameters[:, 0]),
                torch.tanh(directional_parameters[:, 1]),
            ), dim=-1)
            directional_value = directional_prior
            if directional_geometry_override is not None:
                if directional_geometry_override.shape != (
                    self.object_query_count,
                    2,
                ):
                    raise ValueError(
                        "directional_geometry_override must have shape "
                        f"({self.object_query_count}, 2), got "
                        f"{tuple(directional_geometry_override.shape)}"
                    )
                directional_value = directional_geometry_override
            directional_feature = self.generative_directional_projection(
                directional_value
            )
            features = torch.cat((
                features[: self.object_query_count] + directional_feature,
                features[self.object_query_count :],
            ))
            latent_metrics.update({
                "generative_directional_prior": directional_prior,
                "generative_used_directional_override": directional_prior.new_tensor(
                    float(directional_geometry_override is not None)
                ),
            })
        parameters = self.decoder(features)

        radial = 0.65 + 0.45 * torch.sigmoid(parameters[: self.object_query_count, 0:1])
        local = 0.25 * torch.tanh(parameters[: self.object_query_count, 1:4])
        object_xyz = frame.centre[None] + frame.radius * (
            radial * self.object_directions + local
        )
        background_offset = (
            torch.tanh(parameters[self.object_query_count :, 1:4])
            * background_base_scale[:, None] * 2.0
        )
        xyz = torch.cat((object_xyz, background_xyz + background_offset), dim=0)
        scale = proposal_scale[:, None] * torch.exp(parameters[:, 4:7].clamp(-1.5, 1.5))
        identity = parameters.new_tensor((1.0, 0.0, 0.0, 0.0))
        rotation = F.normalize(parameters[:, 7:11] + identity, dim=-1)
        opacity = 0.80 * torch.sigmoid(parameters[:, 11:12])
        color = torch.sigmoid(parameters[:, 12:15])
        result = {
            "xyz": xyz, "rotation": rotation, "scale": scale,
            "opacity": opacity, "color": color, "branch_id": types,
            # Training gates may use one shared final attribute decoder for
            # visible and missing anchors.  Expose the query features before
            # the legacy attribute head without changing rendered outputs.
            "_decoder_features": features,
            **latent_metrics,
        }
        if self.independent_directional_slots > 0:
            slots = self.independent_directional_slots
            proposal = self.independent_proposal_head(
                features[: self.object_query_count]
            ).view(self.object_query_count, slots, 11)
            log_min = math.log(self.independent_radial_min_ratio)
            log_span = math.log(
                self.independent_radial_max_ratio
                / self.independent_radial_min_ratio
            )
            if self.independent_use_foreground_gauge:
                if object_radial_gauge is None or object_radial_gauge.shape != (
                    self.object_query_count,
                ):
                    raise ValueError(
                        "foreground-gauged proposals require one radial gauge "
                        f"per object direction, got {None if object_radial_gauge is None else object_radial_gauge.shape}"
                    )
                slot_offset = torch.linspace(
                    -0.18,
                    0.18,
                    slots,
                    device=proposal.device,
                    dtype=proposal.dtype,
                )[None, :, None]
                proposal_radius = object_radial_gauge[:, None, None] * torch.exp(
                    slot_offset
                    + self.independent_log_residual_bound
                    * torch.tanh(proposal[..., 0:1])
                )
                proposal_radius = proposal_radius.clamp(
                    self.independent_radial_min_ratio,
                    self.independent_radial_max_ratio,
                )
                local_gauge = object_radial_gauge[:, None, None]
                proposal_radial_prior = torch.tanh(
                    proposal[..., 0:1]
                ).square().mean()
            else:
                proposal_radius = torch.exp(
                    log_min + log_span * torch.sigmoid(proposal[..., 0:1])
                )
                local_gauge = proposal_radius
                normalized_log_radius = (
                    proposal_radius.log() - math.log(0.85)
                ) / max(log_span, 1e-6)
                proposal_radial_prior = normalized_log_radius.square().mean()
            proposal_local = (
                self.independent_local_bound_ratio
                * torch.tanh(proposal[..., 1:4])
            )
            proposal_xyz = frame.centre[None, None] + frame.radius * (
                proposal_radius * self.object_directions[:, None]
                + local_gauge * proposal_local
            )
            proposal_scale = object_scale[:, None, None] * torch.exp(
                proposal[..., 4:7].clamp(-1.5, 2.0)
            )
            proposal_occupancy = torch.sigmoid(proposal[..., 7:8])
            proposal_selection, proposal_selected_count = _straight_through_topk(
                proposal_occupancy, self.independent_topk_budget
            )
            effective_proposal_occupancy = (
                proposal_occupancy * proposal_selection
            )
            proposal_opacity = 0.80 * effective_proposal_occupancy
            proposal_color = (
                color[: self.object_query_count, None]
                + 0.20 * torch.tanh(proposal[..., 8:11])
            ).clamp(0.0, 1.0)
            proposal_rotation = rotation[: self.object_query_count, None].expand(
                -1, slots, -1
            )
            proposal_count = self.object_query_count * slots
            result.update({
                "xyz": torch.cat((result["xyz"], proposal_xyz.reshape(-1, 3))),
                "rotation": torch.cat((
                    result["rotation"], proposal_rotation.reshape(-1, 4)
                )),
                "scale": torch.cat((
                    result["scale"], proposal_scale.reshape(-1, 3)
                )),
                "opacity": torch.cat((
                    result["opacity"], proposal_opacity.reshape(-1, 1)
                )),
                "color": torch.cat((
                    result["color"], proposal_color.reshape(-1, 3)
                )),
                "branch_id": torch.cat((
                    result["branch_id"],
                    torch.zeros(proposal_count, dtype=torch.long, device=types.device),
                )),
                "is_independent": torch.cat((
                    torch.zeros(self.query_count, dtype=torch.bool, device=types.device),
                    torch.ones(proposal_count, dtype=torch.bool, device=types.device),
                )),
                "proposal_occupancy": torch.cat((
                    opacity.new_zeros(self.query_count, 1),
                    effective_proposal_occupancy.reshape(-1, 1),
                )),
                # Teacher geometry must supervise the learned ranking score,
                # not the hard Top-k-masked forward occupancy.  Otherwise all
                # initially unselected positive Teacher slots receive a
                # saturated -log(eps) penalty that overwhelms photometric
                # learning.
                "proposal_occupancy_raw": torch.cat((
                    opacity.new_zeros(self.query_count, 1),
                    proposal_occupancy.reshape(-1, 1),
                )),
                "proposal_radius_ratio": proposal_radius.mean(),
                "proposal_radial_prior": proposal_radial_prior,
                "independent_selected_count": proposal_selected_count,
                "independent_budget_utilization": proposal_selected_count / max(
                    proposal_count, 1
                ),
                "independent_visibility_power": opacity.new_tensor(
                    self.independent_visibility_power
                ),
                "_decoder_features": torch.cat((
                    result["_decoder_features"],
                    features[: self.object_query_count, None]
                    .expand(-1, slots, -1).reshape(proposal_count, -1),
                )),
            })
            if self.generative_density_children_per_slot > 0:
                children = self.generative_density_children_per_slot
                growth = self.generative_density_head(
                    features[: self.object_query_count]
                ).view(
                    self.object_query_count,
                    slots,
                    children,
                    10,
                )
                child_xyz = proposal_xyz[:, :, None] + (
                    frame.radius
                    * self.generative_density_radius_ratio
                    * torch.tanh(growth[..., 0:3])
                )
                child_scale = proposal_scale[:, :, None] * torch.exp(
                    -0.70 + 0.35 * torch.tanh(growth[..., 3:6])
                )
                growth_score = torch.sigmoid(growth[..., 6:7])
                density_rank = (
                    growth_score
                    * proposal_occupancy[:, :, None]
                    * proposal_selection[:, :, None].detach()
                )
                density_selection, density_selected_count = _straight_through_topk(
                    density_rank, self.generative_density_topk_budget
                )
                effective_growth_score = growth_score * density_selection
                child_opacity = (
                    proposal_opacity[:, :, None] * effective_growth_score
                )
                child_color = (
                    proposal_color[:, :, None]
                    + 0.15 * torch.tanh(growth[..., 7:10])
                ).clamp(0.0, 1.0)
                child_rotation = proposal_rotation[:, :, None].expand(
                    -1, -1, children, -1
                )
                child_count = self.object_query_count * slots * children
                previous_count = result["xyz"].shape[0]
                result.update({
                    "xyz": torch.cat((result["xyz"], child_xyz.reshape(-1, 3))),
                    "rotation": torch.cat((
                        result["rotation"], child_rotation.reshape(-1, 4)
                    )),
                    "scale": torch.cat((
                        result["scale"], child_scale.reshape(-1, 3)
                    )),
                    "opacity": torch.cat((
                        result["opacity"], child_opacity.reshape(-1, 1)
                    )),
                    "color": torch.cat((
                        result["color"], child_color.reshape(-1, 3)
                    )),
                    "branch_id": torch.cat((
                        result["branch_id"],
                        torch.zeros(
                            child_count, dtype=torch.long, device=types.device
                        ),
                    )),
                    # Density children inherit the same visibility-complement
                    # gate as ordered slots, so growth cannot freely overwrite
                    # condition-view evidence.
                    "is_independent": torch.cat((
                        result["is_independent"],
                        torch.ones(
                            child_count, dtype=torch.bool, device=types.device
                        ),
                    )),
                    "proposal_occupancy": torch.cat((
                        result["proposal_occupancy"],
                        (
                            proposal_occupancy[:, :, None] * growth_score
                            * proposal_selection[:, :, None]
                            * density_selection
                        ).reshape(-1, 1),
                    )),
                    "proposal_occupancy_raw": torch.cat((
                        result["proposal_occupancy_raw"],
                        (
                            proposal_occupancy[:, :, None] * growth_score
                        ).reshape(-1, 1),
                    )),
                    "is_density_child": torch.cat((
                        torch.zeros(
                            previous_count, dtype=torch.bool, device=types.device
                        ),
                        torch.ones(
                            child_count, dtype=torch.bool, device=types.device
                        ),
                    )),
                    "density_growth_score": torch.cat((
                        opacity.new_zeros(previous_count, 1),
                        effective_growth_score.reshape(-1, 1),
                    )),
                    "density_selected_count": density_selected_count,
                    "density_budget_utilization": density_selected_count / max(
                        child_count, 1
                    ),
                    "_decoder_features": torch.cat((
                        result["_decoder_features"],
                        features[: self.object_query_count, None, None]
                        .expand(-1, slots, children, -1)
                        .reshape(child_count, -1),
                    )),
                })
        if self.adaptive_opacity_gain:
            # A bounded proposal-wise gain replaces blind global opacity
            # increases. Condition-view distillation and visibility gating
            # still constrain it, while useful missing regions can become
            # denser than the fixed branch multipliers permit.
            result["opacity_gain"] = torch.exp(
                math.log(4.0) * torch.tanh(self.opacity_gain_head(features))
            )
        if self.adaptive_children_per_parent <= 0:
            return result

        # Learned split/clone refinement. Each parent owns a small bounded set
        # of children. Their continuous occupancy is learned through opacity,
        # so useful parents densify while unhelpful parents remain near zero.
        children = self.adaptive_children_per_parent
        split = self.split_head(features).view(self.query_count, children, 10)
        child_anchor_radius_ratio = None
        if self.adaptive_child_anchor_radius:
            fraction = torch.sigmoid(self.anchor_radius_head(features))
            minimum = self.child_anchor_radius_min_ratio
            maximum = torch.where(
                types == 0,
                scale.new_full(types.shape, self.object_child_anchor_radius_max_ratio),
                scale.new_full(
                    types.shape, self.background_child_anchor_radius_max_ratio
                ),
            )
            child_anchor_radius_ratio = minimum + (
                maximum[:, None] - minimum
            ) * fraction
            anchor_k_scale = None
            if self.learn_anchor_k_scale:
                k_to_index = {1: 0, 2: 1, 4: 2, 8: 3}
                condition_count = int(tokens.shape[1])
                if condition_count not in k_to_index:
                    raise ValueError(
                        f"learned anchor K scale has no bin for K={condition_count}"
                    )
                anchor_k_scale = self.anchor_k_log_scale[
                    k_to_index[condition_count]
                ].exp().clamp(0.25, 4.0)
                child_anchor_radius_ratio = torch.minimum(
                    torch.clamp_min(
                        child_anchor_radius_ratio * anchor_k_scale, minimum
                    ),
                    maximum[:, None],
                )
            parent_radius = frame.radius * child_anchor_radius_ratio[..., None]
        elif self.adaptive_child_offset_radius_ratio > 0.0:
            parent_radius = (
                frame.radius
                * self.adaptive_child_offset_radius_ratio
                * torch.ones(
                    self.query_count, 1, 1, device=scale.device, dtype=scale.dtype
                )
            )
        else:
            parent_radius = scale.mean(dim=-1, keepdim=True)[:, None]
        fixed_offset = self.child_directions[None] * 0.75
        learned_offset = torch.tanh(split[..., 0:3]) * 0.75
        child_xyz = xyz[:, None] + parent_radius * (fixed_offset + learned_offset)
        child_scale = scale[:, None] * torch.exp(
            -0.70 + 0.35 * torch.tanh(split[..., 3:6])
        )
        split_score = torch.sigmoid(split[..., 6:7])
        child_opacity = opacity[:, None] * split_score
        child_color = (
            color[:, None] + 0.15 * torch.tanh(split[..., 7:10])
        ).clamp(0.0, 1.0)
        child_rotation = rotation[:, None].expand(-1, children, -1)
        child_branch = types[:, None].expand(-1, children)
        parent_index = torch.arange(self.query_count, device=types.device)[:, None].expand(
            -1, children
        )
        result.update(
            {
                "xyz": torch.cat((xyz, child_xyz.reshape(-1, 3))),
                "rotation": torch.cat((rotation, child_rotation.reshape(-1, 4))),
                "scale": torch.cat((scale, child_scale.reshape(-1, 3))),
                "opacity": torch.cat((opacity, child_opacity.reshape(-1, 1))),
                "color": torch.cat((color, child_color.reshape(-1, 3))),
                "branch_id": torch.cat((types, child_branch.reshape(-1))),
                "is_child": torch.cat(
                    (
                        torch.zeros(self.query_count, dtype=torch.bool, device=types.device),
                        torch.ones(
                            self.query_count * children,
                            dtype=torch.bool,
                            device=types.device,
                        ),
                    )
                ),
                "parent_index": torch.cat(
                    (
                        torch.arange(self.query_count, device=types.device),
                        parent_index.reshape(-1),
                    )
                ),
                "split_score": torch.cat(
                    (
                        torch.ones(self.query_count, 1, device=types.device),
                        split_score.reshape(-1, 1),
                    )
                ),
                "_decoder_features": torch.cat(
                    (
                        features,
                        features[:, None].expand(-1, children, -1).reshape(
                            self.query_count * children, -1
                        ),
                    )
                ),
            }
        )
        if self.learn_child_visibility_power:
            result["child_visibility_power"] = (
                self.child_visibility_log_power.exp().clamp(1.0, 8.0)
            )
        if child_anchor_radius_ratio is not None:
            result["child_anchor_radius_ratio"] = child_anchor_radius_ratio.mean()
            if self.learn_anchor_k_scale:
                result["anchor_k_scale"] = anchor_k_scale
        if self.adaptive_opacity_gain:
            parent_gain = result["opacity_gain"]
            result["opacity_gain"] = torch.cat(
                (
                    parent_gain,
                    parent_gain[:, None].expand(-1, children, -1).reshape(-1, 1),
                )
            )
        return result


def gate_visibility_complement(
    completion: dict,
    prediction: dict,
    foreground_probability: torch.Tensor,
    condition_count: int,
    frame: ObjectFrame,
    condition_base_alpha: torch.Tensor | None = None,
    condition_base_alpha_footprint: bool = False,
    object_scale_cap_ratio: float = 0.04,
    object_silhouette_power: float = 1.0,
    object_silhouette_margin_px: int = 0,
    object_footprint_sigma: float = 0.0,
    object_opacity_multiplier: float = 1.0,
    background_scale_cap_ratio: float = 0.015,
    background_opacity_multiplier: float = 0.10,
    opacity_gate_gradient_floor: float = 0.0,
    apply_visibility_gate: bool = True,
    image_hw: tuple[int, int] = (518, 518),
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Suppress candidates already explained by any real condition view."""

    from gaussian_render_helpers import prepare_cameras

    image_height, image_width = int(image_hw[0]), int(image_hw[1])
    extrinsics, intrinsics, _ = prepare_cameras(
        prediction, image_hw, source_hw=image_hw
    )
    extrinsics, intrinsics = extrinsics[:condition_count], intrinsics[:condition_count]
    xyz = completion["xyz"].float()
    camera_xyz = torch.einsum("kij,nj->kni", extrinsics[:, :3, :3], xyz)
    camera_xyz = camera_xyz + extrinsics[:, None, :3, 3]
    z = camera_xyz[..., 2]
    safe_z = z.clamp_min(1e-4)
    u = intrinsics[:, None, 0, 0] * camera_xyz[..., 0] / safe_z + intrinsics[:, None, 0, 2]
    v = intrinsics[:, None, 1, 1] * camera_xyz[..., 1] / safe_z + intrinsics[:, None, 1, 2]

    depth = prediction["depth"][0, :condition_count].float().clone()
    confidence = prediction["depth_conf"][0, :condition_count].float().clone()
    while depth.ndim > 3 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    while confidence.ndim > 3 and confidence.shape[-1] == 1:
        confidence = confidence.squeeze(-1)
    height, width = depth.shape[-2:]
    u = u * (width - 1) / max(image_width - 1, 1)
    v = v * (height - 1) / max(image_height - 1, 1)
    grid = torch.stack((
        2 * u / max(width - 1, 1) - 1,
        2 * v / max(height - 1, 1) - 1,
    ), dim=-1)[:, :, None]
    sampled_depth = F.grid_sample(
        depth[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0, :, 0]
    sampled_conf = F.grid_sample(
        confidence[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0, :, 0]
    foreground = F.interpolate(
        foreground_probability[:condition_count, None].float(), (height, width),
        mode="bilinear", align_corners=False,
    )
    margin = max(0, int(object_silhouette_margin_px))
    if margin:
        foreground = 1.0 - F.max_pool2d(
            1.0 - foreground,
            kernel_size=2 * margin + 1,
            stride=1,
            padding=margin,
        )
    sampled_foreground = F.grid_sample(
        foreground, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0, :, 0]
    footprint_grid = None
    if float(object_footprint_sigma) > 0.0:
        # A Gaussian centre can be safely hidden while its finite projected
        # footprint crosses the observed silhouette.  Conservatively require
        # the complete 2-sigma footprint to remain inside foreground support.
        max_scale = completion["scale"].float().amax(dim=-1)
        max_scale = torch.minimum(
            max_scale,
            torch.full_like(max_scale, float(frame.radius * object_scale_cap_ratio)),
        )
        radius_canvas = (
            intrinsics[:, None, 0, 0]
            * max_scale[None]
            / safe_z
            * float(object_footprint_sigma)
        )
        radius_x = (
            2.0 * radius_canvas * (width - 1)
            / max(image_width - 1, 1) / max(width - 1, 1)
        )
        radius_y = (
            2.0 * radius_canvas * (height - 1)
            / max(image_height - 1, 1) / max(height - 1, 1)
        )
        directions = grid.new_tensor(
            [
                [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
                [0.7071, 0.7071], [0.7071, -0.7071],
                [-0.7071, 0.7071], [-0.7071, -0.7071],
            ]
        )
        radii = torch.stack((radius_x, radius_y), dim=-1)
        footprint_grid = grid[:, :, 0, None, :] + radii[:, :, None, :] * directions
        footprint_foreground = F.grid_sample(
            foreground,
            footprint_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[:, 0]
        sampled_foreground = torch.minimum(
            sampled_foreground, footprint_foreground.amin(dim=-1)
        )
    in_bounds = (
        (z > 1e-4) & (grid[:, :, 0, 0].abs() <= 1) & (grid[:, :, 0, 1].abs() <= 1)
        & torch.isfinite(sampled_depth) & (sampled_depth > 1e-4)
    )
    conf_scale = torch.quantile(confidence.flatten(1).clamp_min(0), 0.5, dim=1).clamp_min(1e-6)
    reliability_square = (
        sampled_conf.clamp_min(0) / conf_scale[:, None]
    ).clamp(0, 1)
    # sqrt has an infinite derivative at exactly zero.  Zero-confidence pixels
    # are common at valid-canvas boundaries, so the old expression produced a
    # finite forward loss followed by all-NaN completion gradients.  Clamp the
    # derivative domain and explicitly restore an exact zero gate.
    reliable = torch.where(
        reliability_square > 0,
        torch.sqrt(reliability_square.clamp_min(1e-8)),
        torch.zeros_like(reliability_square),
    )
    tolerance = 0.02 * sampled_depth.abs() + 0.02 * frame.radius
    temperature = 0.01 * sampled_depth.abs() + 0.01 * frame.radius
    explained = torch.sigmoid(
        (sampled_depth + tolerance - z) / temperature.clamp_min(1e-4)
    ) * reliable * in_bounds.float()

    # A proposal behind the predicted depth is only harmless in a condition
    # view when the actually rendered base Gaussians are opaque there.  Depth
    # alone is insufficient: reconstruction holes let a nominally occluded
    # completion Gaussian leak through and damage the observed image.  This
    # optional gate uses only the model's own condition-view alpha render.
    base_occlusion_gate = None
    if condition_base_alpha is not None:
        if (
            condition_base_alpha.ndim != 3
            or condition_base_alpha.shape[0] != condition_count
        ):
            raise ValueError(
                "condition_base_alpha must be [condition_count,H,W], got "
                f"{condition_base_alpha.shape}"
            )
        sampled_base_alpha = F.grid_sample(
            condition_base_alpha[:, None].float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[:, 0, :, 0].clamp(0.0, 1.0)
        if bool(condition_base_alpha_footprint) and footprint_grid is not None:
            footprint_base_alpha = F.grid_sample(
                condition_base_alpha[:, None].float(),
                footprint_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )[:, 0].clamp(0.0, 1.0)
            sampled_base_alpha = torch.minimum(
                sampled_base_alpha,
                footprint_base_alpha.amin(dim=-1),
            )
        # Out-of-frustum views place no restriction.  Among views where the
        # proposal projects into the valid canvas, the weakest actual base
        # occlusion controls its global visibility-complement opacity.
        base_occlusion_gate = torch.where(
            in_bounds, sampled_base_alpha, torch.ones_like(sampled_base_alpha)
        ).amin(dim=0)

    branch = completion["branch_id"]
    object_query = branch == 0
    # Object proposals outside predicted foreground are protected from halo.
    object_support = sampled_foreground.clamp(0.0, 1.0).pow(
        float(object_silhouette_power)
    )
    object_protected = torch.maximum(
        explained,
        (1.0 - object_support) * in_bounds.float(),
    )
    explained = torch.where(object_query[None], object_protected, explained)
    missing = (1.0 - explained.amax(dim=0)).clamp(0, 1)
    if base_occlusion_gate is not None and "is_independent" in completion:
        missing = torch.where(
            completion["is_independent"],
            missing * base_occlusion_gate,
            missing,
        )
    gated = dict(completion)
    opacity_gate = missing[:, None]
    if "child_visibility_power" in completion and "is_child" in completion:
        child_power = completion["child_visibility_power"].to(
            device=opacity_gate.device, dtype=opacity_gate.dtype
        )
        child_gate = opacity_gate.clamp_min(1e-6).pow(child_power)
        opacity_gate = torch.where(
            completion["is_child"][:, None], child_gate, opacity_gate
        )
    if "independent_visibility_power" in completion and "is_independent" in completion:
        independent_power = completion["independent_visibility_power"].to(
            device=opacity_gate.device, dtype=opacity_gate.dtype
        )
        independent_gate = opacity_gate.clamp_min(1e-6).pow(independent_power)
        opacity_gate = torch.where(
            completion["is_independent"][:, None], independent_gate, opacity_gate
        )
    gated_opacity = completion["opacity"] * (
        opacity_gate if apply_visibility_gate else torch.ones_like(opacity_gate)
    )
    gradient_floor = float(opacity_gate_gradient_floor)
    if gradient_floor > 0.0:
        # Preserve the exact visibility-gated forward value while preventing
        # a zero gate from also becoming an irreversible zero-gradient basin.
        # At gradient_floor=1, opacity receives the identity gradient and the
        # field cannot learn to hide proposals behind the gate itself.
        straight_through = (
            completion["opacity"]
            * (1.0 - missing[:, None])
            * min(gradient_floor, 1.0)
        )
        gated_opacity = gated_opacity + straight_through - straight_through.detach()
    gated["opacity"] = gated_opacity
    # Limit footprints independently for the compact object and wider
    # background supports.
    object_cap = frame.radius * float(object_scale_cap_ratio)
    background_cap = frame.radius * float(background_scale_cap_ratio)
    cap = torch.where(object_query, object_cap, background_cap)
    gated["scale"] = torch.minimum(completion["scale"], cap[:, None])
    # Background anchors are deliberately located behind observed surfaces.
    # Large ellipsoids can nevertheless cross those surfaces and overwrite
    # condition pixels.  Start this new branch near a no-op and let held-out
    # real-view supervision increase its opacity only where useful.
    opacity_scale = torch.where(
        object_query,
        torch.full_like(missing, float(object_opacity_multiplier)),
        torch.full_like(missing, float(background_opacity_multiplier)),
    )
    gated["opacity"] = gated["opacity"] * opacity_scale[:, None]
    if "opacity_gain" in completion:
        gated["opacity"] = (
            gated["opacity"] * completion["opacity_gain"].clamp(0.25, 4.0)
        ).clamp_max(0.99)
    return gated, missing


def select_branch(completion: dict, branch: int) -> dict[str, torch.Tensor]:
    selector = completion["branch_id"] == int(branch)
    return {
        key: completion[key][selector]
        for key in ("xyz", "rotation", "scale", "opacity", "color")
    }
