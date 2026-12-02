"""One final attribute decoder for visible and missing Gaussians.

The visible VGGT-G set and the visibility-complement proposals are treated as
geometry anchors, not as two independently rendered predictions.  Their
features and anchor attributes are passed through one shared residual decoder
that emits the final xyz, rotation, scale, opacity and colour for every
Gaussian in the scene.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


GAUSSIAN_KEYS = ("xyz", "rotation", "scale", "opacity", "color")


def _logit(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(1e-5, 1.0 - 1e-5)
    return torch.log(value) - torch.log1p(-value)


def gather_visible_patch_features(
    tokens: torch.Tensor,
    selections: list[torch.Tensor],
    image_hw: tuple[int, int],
    patch_size: int = 14,
) -> torch.Tensor:
    """Gather the patch token corresponding to each selected dense Gaussian."""

    if tokens.shape[0] != 1 or tokens.shape[1] != len(selections):
        raise ValueError("token batch/view count does not match dense selections")
    height, width = int(image_hw[0]), int(image_hw[1])
    patch_h, patch_w = height // patch_size, width // patch_size
    if patch_h * patch_w != tokens.shape[2]:
        raise ValueError(
            f"patch grid {patch_h}x{patch_w} does not match {tokens.shape[2]} tokens"
        )
    gathered = []
    for view, index in enumerate(selections):
        y = torch.div(index, width, rounding_mode="floor")
        x = index.remainder(width)
        patch_index = torch.div(y, patch_size, rounding_mode="floor") * patch_w
        patch_index = patch_index + torch.div(x, patch_size, rounding_mode="floor")
        gathered.append(tokens[0, view, patch_index].float())
    return torch.cat(gathered, dim=0)


def gather_compact_visible_patch_features(
    tokens: torch.Tensor,
    selections: list[torch.Tensor],
    image_hw: tuple[int, int],
    patch_size: int = 14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unique visible patch features and a Gaussian-to-patch map."""

    if tokens.shape[0] != 1 or tokens.shape[1] != len(selections):
        raise ValueError("token batch/view count does not match dense selections")
    height, width = int(image_hw[0]), int(image_hw[1])
    patch_h, patch_w = height // patch_size, width // patch_size
    patches_per_view = patch_h * patch_w
    if patches_per_view != tokens.shape[2]:
        raise ValueError(
            f"patch grid {patch_h}x{patch_w} does not match {tokens.shape[2]} tokens"
        )
    global_patch_indices = []
    for view, index in enumerate(selections):
        y = torch.div(index, width, rounding_mode="floor")
        x = index.remainder(width)
        local = torch.div(y, patch_size, rounding_mode="floor") * patch_w
        local = local + torch.div(x, patch_size, rounding_mode="floor")
        global_patch_indices.append(local + view * patches_per_view)
    global_patch_indices = torch.cat(global_patch_indices)
    unique, inverse = torch.unique(global_patch_indices, sorted=True, return_inverse=True)
    flat_tokens = tokens[0].reshape(-1, tokens.shape[-1])
    return flat_tokens[unique].float(), inverse


class UnifiedGaussianAttributeDecoder(nn.Module):
    """Shared residual decoder producing all final Gaussian attributes."""

    def __init__(
        self,
        visible_token_dim: int = 2048,
        missing_feature_dim: int = 128,
        hidden_dim: int = 192,
        visible_xyz_scale_multiplier: float = 2.0,
        object_xyz_radius_ratio: float = 0.08,
        background_xyz_radius_ratio: float = 0.03,
        latent_count: int = 0,
        latent_depth: int = 2,
        latent_heads: int = 8,
        latent_memory_limit: int = 4096,
        object_final_scale_cap_ratio: float = 0.0,
        background_final_scale_cap_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        self.visible_xyz_scale_multiplier = float(visible_xyz_scale_multiplier)
        self.object_xyz_radius_ratio = float(object_xyz_radius_ratio)
        self.background_xyz_radius_ratio = float(background_xyz_radius_ratio)
        self.latent_count = int(latent_count)
        self.latent_memory_limit = int(latent_memory_limit)
        self.object_final_scale_cap_ratio = float(object_final_scale_cap_ratio)
        self.background_final_scale_cap_ratio = float(
            background_final_scale_cap_ratio
        )
        self.visible_projection = nn.Sequential(
            nn.LayerNorm(visible_token_dim), nn.Linear(visible_token_dim, hidden_dim)
        )
        self.missing_projection = nn.Sequential(
            nn.LayerNorm(missing_feature_dim), nn.Linear(missing_feature_dim, hidden_dim)
        )
        self.role_embedding = nn.Embedding(3, hidden_dim)
        self.anchor_projection = nn.Sequential(
            nn.Linear(14, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.shared_decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 14),
        )
        nn.init.zeros_(self.shared_decoder[-1].weight)
        nn.init.zeros_(self.shared_decoder[-1].bias)
        if self.latent_count > 0:
            self.latent_queries = nn.Parameter(
                torch.randn(self.latent_count, hidden_dim) * 0.02
            )
            self.latent_cross_attention = nn.MultiheadAttention(
                hidden_dim, latent_heads, batch_first=True
            )
            self.latent_cross_norm = nn.LayerNorm(hidden_dim)
            latent_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=latent_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.latent_transformer = nn.TransformerEncoder(
                latent_layer, num_layers=int(latent_depth)
            )
            self.token_cross_attention = nn.MultiheadAttention(
                hidden_dim, latent_heads, batch_first=True
            )
            self.token_cross_norm = nn.LayerNorm(hidden_dim)

    def _global_latent_mix(
        self,
        visible_hidden: torch.Tensor,
        missing_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Jointly condition visible and missing tokens through one 3D latent."""

        if self.latent_count <= 0:
            return visible_hidden, missing_hidden
        tokens = torch.cat((visible_hidden, missing_hidden), dim=0)
        memory = tokens
        if len(memory) > self.latent_memory_limit:
            index = torch.linspace(
                0, len(memory) - 1, self.latent_memory_limit,
                device=memory.device,
            ).round().long()
            memory = memory[index]
        latent = self.latent_queries.to(tokens)[None]
        update, _ = self.latent_cross_attention(
            latent, memory[None], memory[None], need_weights=False
        )
        latent = self.latent_cross_norm(latent + update)
        latent = self.latent_transformer(latent)
        update, _ = self.token_cross_attention(
            tokens[None], latent, latent, need_weights=False
        )
        tokens = self.token_cross_norm(tokens[None] + update)[0]
        return tokens[: len(visible_hidden)], tokens[len(visible_hidden) :]

    def _anchor_descriptor(
        self,
        anchor: dict[str, torch.Tensor],
        centre: torch.Tensor,
        radius: torch.Tensor,
    ) -> torch.Tensor:
        radius = radius.float().clamp_min(1e-6)
        relative_xyz = (anchor["xyz"].float() - centre.float()[None]) / radius
        log_scale = torch.log(anchor["scale"].float().clamp_min(1e-8) / radius)
        return torch.cat(
            (
                relative_xyz,
                anchor["rotation"].float(),
                log_scale,
                _logit(anchor["opacity"].float()),
                _logit(anchor["color"].float()),
            ),
            dim=-1,
        )

    def _decode(
        self,
        anchor: dict[str, torch.Tensor],
        features: torch.Tensor,
        roles: torch.Tensor,
        centre: torch.Tensor,
        radius: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        descriptor = self._anchor_descriptor(anchor, centre, radius)
        hidden = features + self.role_embedding(roles) + self.anchor_projection(descriptor)
        raw = self.shared_decoder(hidden)
        return self._apply_raw(anchor, roles, raw, radius), raw

    def _apply_raw(
        self,
        anchor: dict[str, torch.Tensor],
        roles: torch.Tensor,
        raw: torch.Tensor,
        radius: torch.Tensor,
        residual_gate: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if residual_gate is None:
            residual_gate = raw.new_ones((len(raw), 1))
        if residual_gate.shape != (len(raw), 1):
            raise ValueError("residual_gate must have shape [gaussians, 1]")
        # Surface ownership is applied to the residual rather than to the
        # anchor opacity.  High-confidence visible anchors therefore remain
        # exact VGGT-G observations, while low-confidence/boundary anchors can
        # receive a small shared-decoder correction.  Missing anchors retain
        # a gate of one and are still emitted by the same decoder.
        raw = raw * residual_gate.to(device=raw.device, dtype=raw.dtype)
        visible = roles == 0
        background_missing = roles == 2
        xyz_bound = anchor["scale"].float().mean(dim=-1, keepdim=True)
        xyz_bound = torch.where(
            visible[:, None],
            xyz_bound * self.visible_xyz_scale_multiplier,
            xyz_bound.new_full(xyz_bound.shape, float(radius) * self.object_xyz_radius_ratio),
        )
        xyz_bound = torch.where(
            background_missing[:, None],
            xyz_bound.new_full(xyz_bound.shape, float(radius) * self.background_xyz_radius_ratio),
            xyz_bound,
        )
        xyz = anchor["xyz"].float() + xyz_bound * torch.tanh(raw[:, 0:3])
        rotation = F.normalize(
            anchor["rotation"].float() + 0.25 * torch.tanh(raw[:, 3:7]), dim=-1
        )
        scale = anchor["scale"].float() * torch.exp(0.75 * torch.tanh(raw[:, 7:10]))
        if self.object_final_scale_cap_ratio > 0.0:
            object_cap = scale.new_tensor(
                float(radius) * self.object_final_scale_cap_ratio
            )
            scale = torch.where(
                (roles == 1)[:, None], torch.minimum(scale, object_cap), scale
            )
        if self.background_final_scale_cap_ratio > 0.0:
            background_cap = scale.new_tensor(
                float(radius) * self.background_final_scale_cap_ratio
            )
            scale = torch.where(
                (roles == 2)[:, None],
                torch.minimum(scale, background_cap),
                scale,
            )
        opacity_bound = torch.where(
            visible[:, None], raw.new_full((len(raw), 1), 2.0), raw.new_full((len(raw), 1), 6.0)
        )
        opacity = torch.sigmoid(_logit(anchor["opacity"].float()) + opacity_bound * torch.tanh(raw[:, 10:11]))
        # Preserve frozen sparse Top-k support.  The shared decoder refines the
        # selected proposals but cannot turn every rejected proposal back on.
        missing_active = (anchor["opacity"].float() > 0.0).float()
        opacity = torch.where(visible[:, None], opacity, opacity * missing_active)
        color = torch.sigmoid(_logit(anchor["color"].float()) + 2.0 * torch.tanh(raw[:, 11:14]))
        return {
            "xyz": xyz,
            "rotation": rotation,
            "scale": scale,
            "opacity": opacity,
            "color": color,
        }

    def forward(
        self,
        visible_anchor: dict[str, torch.Tensor],
        visible_tokens: torch.Tensor,
        missing_anchor: dict[str, torch.Tensor],
        missing_features: torch.Tensor,
        centre: torch.Tensor,
        radius: torch.Tensor,
        visible_feature_index: torch.Tensor | None = None,
        visible_residual_gate: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        visible_count = int(visible_anchor["xyz"].shape[0])
        missing_count = int(missing_anchor["xyz"].shape[0])
        if visible_feature_index is None and visible_tokens.shape[0] != visible_count:
            raise ValueError("visible feature/anchor count mismatch")
        if visible_feature_index is not None:
            if visible_feature_index.shape != (visible_count,):
                raise ValueError("visible_feature_index must map every visible anchor")
            if int(visible_feature_index.max()) >= visible_tokens.shape[0]:
                raise ValueError("visible_feature_index exceeds compact feature count")
        if missing_features.shape[0] != missing_count:
            raise ValueError("missing feature/anchor count mismatch")
        if visible_residual_gate is None:
            visible_residual_gate = visible_anchor["xyz"].new_ones(
                (visible_count, 1)
            )
        if visible_residual_gate.shape != (visible_count, 1):
            raise ValueError(
                "visible_residual_gate must have shape [visible_gaussians, 1]"
            )
        residual_gate = torch.cat(
            (
                visible_residual_gate.float(),
                visible_residual_gate.new_ones((missing_count, 1)).float(),
            ),
            dim=0,
        )

        anchors = {
            key: torch.cat((visible_anchor[key].float(), missing_anchor[key].float()), dim=0)
            for key in GAUSSIAN_KEYS
        }
        missing_branch = missing_anchor["branch_id"].long()
        roles = torch.cat(
            (
                missing_branch.new_zeros(visible_count),
                missing_branch + 1,
            )
        )
        if visible_feature_index is None:
            visible_hidden = (
                self.visible_projection(visible_tokens.float())
                + self.role_embedding.weight[0][None]
                + self.anchor_projection(
                    self._anchor_descriptor(visible_anchor, centre, radius)
                )
            )
            missing_roles = roles[visible_count:]
            missing_hidden = (
                self.missing_projection(missing_features.float())
                + self.role_embedding(missing_roles)
                + self.anchor_projection(
                    self._anchor_descriptor(missing_anchor, centre, radius)
                )
            )
            visible_hidden, missing_hidden = self._global_latent_mix(
                visible_hidden, missing_hidden
            )
            hidden = torch.cat((visible_hidden, missing_hidden), dim=0)
            raw = self.shared_decoder(hidden)
            decoded = self._apply_raw(
                anchors, roles, raw, radius, residual_gate=residual_gate
            )
        else:
            # Predict one visible residual per 14x14 patch and broadcast it to
            # all dense per-pixel anchors.  This preserves the complete VGGT-G
            # reconstruction without materialising a 2048-D token per pixel.
            compact_count = int(visible_tokens.shape[0])
            visible_descriptor = self._anchor_descriptor(
                visible_anchor, centre, radius
            )
            descriptor_sum = visible_descriptor.new_zeros(compact_count, 14)
            descriptor_sum.index_add_(0, visible_feature_index, visible_descriptor)
            descriptor_count = visible_descriptor.new_zeros(compact_count, 1)
            descriptor_count.index_add_(
                0,
                visible_feature_index,
                visible_descriptor.new_ones(visible_count, 1),
            )
            compact_descriptor = descriptor_sum / descriptor_count.clamp_min(1.0)
            visible_hidden = (
                self.visible_projection(visible_tokens.float())
                + self.role_embedding.weight[0][None]
                + self.anchor_projection(compact_descriptor)
            )
            raw_visible_compact = self.shared_decoder(visible_hidden)
            raw_visible = raw_visible_compact[visible_feature_index]

            missing_roles = roles[visible_count:]
            missing_descriptor = self._anchor_descriptor(
                missing_anchor, centre, radius
            )
            missing_hidden = (
                self.missing_projection(missing_features.float())
                + self.role_embedding(missing_roles)
                + self.anchor_projection(missing_descriptor)
            )
            visible_hidden, missing_hidden = self._global_latent_mix(
                visible_hidden, missing_hidden
            )
            raw_missing = self.shared_decoder(missing_hidden)
            raw = torch.cat((raw_visible, raw_missing), dim=0)

            # Apply the already-decoded shared residuals to all anchors.
            decoded = self._apply_raw(
                anchors, roles, raw, radius, residual_gate=residual_gate
            )
        decoded["unified_role"] = roles
        missing = dict(missing_anchor)
        for key in GAUSSIAN_KEYS:
            missing[key] = decoded[key][visible_count:]
        missing["unified_role"] = roles[visible_count:]
        return decoded, missing, raw


def identity_regularizer(raw: torch.Tensor) -> torch.Tensor:
    # Squared raw residuals can overflow before tanh bounds are applied when
    # an upstream feature occasionally spikes.  Smooth-L1 preserves the same
    # zero-residual optimum while giving a bounded large-residual gradient and
    # a finite linear tail.
    return F.smooth_l1_loss(raw.float(), torch.zeros_like(raw, dtype=torch.float32))

