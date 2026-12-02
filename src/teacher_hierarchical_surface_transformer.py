"""Hierarchical surface-anchor decoder for uCO3D Teacher Gaussians."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from teacher_latent_transformer import CrossAttentionBlock


class TeacherHierarchicalSurfaceTransformer(nn.Module):
    """Decode scene-adaptive surface Gaussians from coarse spatial anchors.

    A coarse query attends to the scene latent.  Each coarse cell then spawns a
    small fixed set of local child candidates, but a learned scene-level count
    and hierarchical occupancy logits decide how many candidates are active.
    XYZ residuals remain bounded inside their child cells.
    """

    def __init__(
        self,
        point_feature_dim: int = 13,
        model_dim: int = 384,
        latent_tokens: int = 128,
        coarse_resolution: int = 12,
        children_per_axis: int = 2,
        grid_extent: float = 1.5,
        heads: int = 8,
        latent_depth: int = 8,
        appearance_latent_depth: int = 4,
        decoder_depth: int = 2,
        dense_anchor_budget: int = 0,
        dense_slots_per_anchor: int = 0,
        dense_output_count: int = 0,
        dense_min_output_count: int = 1024,
        dense_local_dim: int = 64,
        dense_decoder_mode: str = "grid_slots",
        surface_query_count: int = 512,
        split_levels: int = 6,
    ):
        super().__init__()
        self.coarse_resolution = int(coarse_resolution)
        self.children_per_axis = int(children_per_axis)
        self.grid_extent = float(grid_extent)
        self.fine_resolution = self.coarse_resolution * self.children_per_axis
        self.child_count = self.children_per_axis ** 3
        self.coarse_voxel_size = 2.0 * self.grid_extent / self.coarse_resolution
        self.fine_voxel_size = self.coarse_voxel_size / self.children_per_axis
        self.dense_anchor_budget = int(dense_anchor_budget)
        self.dense_slots_per_anchor = int(dense_slots_per_anchor)
        self.dense_output_count = int(dense_output_count)
        self.dense_min_output_count = int(dense_min_output_count)
        self.dense_local_dim = int(dense_local_dim)
        self.dense_decoder_mode = str(dense_decoder_mode)
        self.surface_query_count = int(surface_query_count)
        self.split_levels = int(split_levels)

        # Geometry does not receive RGB, preventing appearance gradients from
        # distorting occupancy and xyz.  Appearance keeps the complete Teacher
        # feature vector and is decoded through an independent latent set.
        self.geometry_point_embed = nn.Sequential(
            nn.Linear(point_feature_dim - 3, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.geometry_latents = nn.Parameter(
            torch.randn(1, latent_tokens, model_dim) * model_dim ** -0.5
        )
        self.geometry_encoder_cross = CrossAttentionBlock(model_dim, heads)
        geometry_encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.geometry_latent_transformer = nn.TransformerEncoder(
            geometry_encoder_layer,
            num_layers=latent_depth,
            norm=nn.LayerNorm(model_dim),
        )
        self.appearance_point_embed = nn.Sequential(
            nn.Linear(point_feature_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.appearance_latents = nn.Parameter(
            torch.randn(1, latent_tokens, model_dim) * model_dim ** -0.5
        )
        self.appearance_encoder_cross = CrossAttentionBlock(model_dim, heads)
        appearance_encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.appearance_latent_transformer = nn.TransformerEncoder(
            appearance_encoder_layer,
            num_layers=appearance_latent_depth,
            norm=nn.LayerNorm(model_dim),
        )

        coarse_half = self.coarse_voxel_size / 2.0
        coarse_axis = torch.linspace(
            -self.grid_extent + coarse_half,
            self.grid_extent - coarse_half,
            self.coarse_resolution,
        )
        coarse_centers = torch.stack(
            torch.meshgrid(coarse_axis, coarse_axis, coarse_axis, indexing="ij"),
            dim=-1,
        ).reshape(-1, 3)
        child_axis = (
            torch.arange(self.children_per_axis, dtype=torch.float32) + 0.5
        ) * self.fine_voxel_size - coarse_half
        child_offsets = torch.stack(
            torch.meshgrid(child_axis, child_axis, child_axis, indexing="ij"),
            dim=-1,
        ).reshape(-1, 3)
        hierarchical_fine_centers = (
            coarse_centers[:, None, :] + child_offsets[None, :, :]
        ).reshape(-1, 3)
        coarse_index_axis = torch.arange(self.coarse_resolution)
        coarse_indices = torch.stack(
            torch.meshgrid(
                coarse_index_axis,
                coarse_index_axis,
                coarse_index_axis,
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 3)
        child_index_axis = torch.arange(self.children_per_axis)
        child_indices = torch.stack(
            torch.meshgrid(
                child_index_axis,
                child_index_axis,
                child_index_axis,
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 3)
        global_indices = (
            coarse_indices[:, None, :] * self.children_per_axis
            + child_indices[None, :, :]
        ).reshape(-1, 3)
        hierarchical_to_global = (
            global_indices[:, 0] * self.fine_resolution * self.fine_resolution
            + global_indices[:, 1] * self.fine_resolution
            + global_indices[:, 2]
        )
        global_to_hierarchical = torch.empty_like(hierarchical_to_global)
        global_to_hierarchical[hierarchical_to_global] = torch.arange(
            hierarchical_to_global.numel()
        )
        fine_centers = hierarchical_fine_centers[global_to_hierarchical]
        self.register_buffer("coarse_centers", coarse_centers, persistent=True)
        self.register_buffer("child_offsets", child_offsets, persistent=True)
        self.register_buffer(
            "hierarchical_to_global", hierarchical_to_global, persistent=True
        )
        self.register_buffer(
            "global_to_hierarchical", global_to_hierarchical, persistent=True
        )
        self.register_buffer("fine_centers", fine_centers, persistent=True)

        frequencies = 2.0 ** torch.arange(4).float() * math.pi
        self.register_buffer("position_frequencies", frequencies, persistent=False)
        position_dim = 3 + 3 * 4 * 2
        self.position_embed = nn.Sequential(
            nn.Linear(position_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.coarse_decoder = nn.ModuleList(
            CrossAttentionBlock(model_dim, heads) for _ in range(decoder_depth)
        )
        self.coarse_norm = nn.LayerNorm(model_dim)
        self.coarse_occupancy_head = nn.Linear(model_dim, 1)
        self.child_embeddings = nn.Parameter(
            torch.randn(1, 1, self.child_count, model_dim) * model_dim ** -0.5
        )
        self.child_mlp = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
        )
        # Geometry head: occupancy, density, xyz, scale, opacity, quaternion,
        # and explicit surface normal. RGB is decoded by a separate branch.
        self.child_head = nn.Linear(model_dim, 16)
        self.appearance_position_embed = nn.Sequential(
            nn.Linear(position_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.appearance_coarse_decoder = nn.ModuleList(
            CrossAttentionBlock(model_dim, heads) for _ in range(decoder_depth)
        )
        self.appearance_coarse_norm = nn.LayerNorm(model_dim)
        self.appearance_child_embeddings = nn.Parameter(
            torch.randn(1, 1, self.child_count, model_dim) * model_dim ** -0.5
        )
        self.appearance_child_mlp = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
        )
        self.rgb_head = nn.Linear(model_dim, 3)
        self.count_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim // 2),
            nn.GELU(),
            nn.Linear(model_dim // 2, 1),
        )
        nn.init.constant_(self.count_head[-1].bias, math.log(650.0 + 1.0))

        # Optional renderable densification decoder.  The hierarchical branch
        # predicts surface anchors; this factorised local branch expands the
        # strongest anchors into many bounded child Gaussians without creating
        # a prohibitively large [voxel, slot, model_dim] tensor.
        if self.dense_slots_per_anchor > 0 and self.dense_decoder_mode == "grid_slots":
            self.dense_geometry_anchor = nn.Linear(model_dim, self.dense_local_dim)
            self.dense_appearance_anchor = nn.Linear(model_dim, self.dense_local_dim)
            self.dense_slot_embeddings = nn.Parameter(
                torch.randn(
                    1, 1, self.dense_slots_per_anchor, self.dense_local_dim
                )
                * self.dense_local_dim ** -0.5
            )
            self.dense_geometry_mlp = nn.Sequential(
                nn.LayerNorm(self.dense_local_dim),
                nn.Linear(self.dense_local_dim, self.dense_local_dim),
                nn.GELU(),
                nn.Linear(self.dense_local_dim, 14),
            )
            self.dense_appearance_mlp = nn.Sequential(
                nn.LayerNorm(self.dense_local_dim),
                nn.Linear(self.dense_local_dim, self.dense_local_dim),
                nn.GELU(),
                nn.Linear(self.dense_local_dim, 3),
            )
            self.dense_count_head = nn.Sequential(
                nn.LayerNorm(model_dim),
                nn.Linear(model_dim, model_dim // 2),
                nn.GELU(),
                nn.Linear(model_dim // 2, 1),
            )
            nn.init.constant_(
                self.dense_count_head[-1].bias, math.log(8192.0 + 1.0)
            )
            # Start from the already-trained anchor attributes.  Slot
            # embeddings break symmetry as soon as the final layer updates.
            nn.init.zeros_(self.dense_geometry_mlp[-1].weight)
            nn.init.zeros_(self.dense_geometry_mlp[-1].bias)
            nn.init.zeros_(self.dense_appearance_mlp[-1].weight)
            nn.init.zeros_(self.dense_appearance_mlp[-1].bias)
        elif self.dense_decoder_mode == "surface_split":
            # Object-conditioned surface queries are sampled from the visible
            # input Gaussian pool.  Each query predicts a coarse completion
            # surface and an explicit binary split tree.  Unlike the previous
            # regular slot lattice, every child is produced by splitting a
            # parent Gaussian into two smaller, displaced Gaussians.
            self.surface_geometry_cross = CrossAttentionBlock(model_dim, heads)
            self.surface_appearance_cross = CrossAttentionBlock(model_dim, heads)
            self.surface_geometry_norm = nn.LayerNorm(model_dim)
            self.surface_appearance_norm = nn.LayerNorm(model_dim)
            self.surface_geometry_project = nn.Linear(model_dim, self.dense_local_dim)
            self.surface_appearance_project = nn.Linear(model_dim, self.dense_local_dim)
            self.surface_root_geometry = nn.Sequential(
                nn.LayerNorm(self.dense_local_dim),
                nn.Linear(self.dense_local_dim, self.dense_local_dim),
                nn.GELU(),
                # xyz, scale, opacity, quaternion, normal, score
                nn.Linear(self.dense_local_dim, 15),
            )
            self.surface_root_appearance = nn.Sequential(
                nn.LayerNorm(self.dense_local_dim),
                nn.Linear(self.dense_local_dim, 3),
            )
            self.split_level_embeddings = nn.Parameter(
                torch.randn(self.split_levels, self.dense_local_dim)
                * self.dense_local_dim ** -0.5
            )
            self.split_geometry_mlps = nn.ModuleList(
                nn.Sequential(
                    nn.LayerNorm(self.dense_local_dim),
                    nn.Linear(self.dense_local_dim, self.dense_local_dim),
                    nn.GELU(),
                    # feature delta, direction, fraction, shrink xyz,
                    # quaternion delta, normal delta, split priority
                    nn.Linear(self.dense_local_dim, self.dense_local_dim + 15),
                )
                for _ in range(self.split_levels)
            )
            self.split_appearance_mlps = nn.ModuleList(
                nn.Sequential(
                    nn.LayerNorm(self.dense_local_dim),
                    nn.Linear(self.dense_local_dim, self.dense_local_dim + 3),
                )
                for _ in range(self.split_levels)
            )
            self.dense_count_head = nn.Sequential(
                nn.LayerNorm(model_dim),
                nn.Linear(model_dim, model_dim // 2),
                nn.GELU(),
                nn.Linear(model_dim // 2, 1),
            )
            self.dense_presence_head = nn.Sequential(
                nn.LayerNorm(model_dim),
                nn.Linear(model_dim, model_dim // 4),
                nn.GELU(),
                nn.Linear(model_dim // 4, 1),
            )
            nn.init.constant_(self.dense_count_head[-1].bias, math.log(8192.0 + 1.0))
            # Start active so early dense matching has support; the explicit
            # zero-completion target can subsequently close this gate.
            nn.init.constant_(self.dense_presence_head[-1].bias, 2.0)

    def position_features(self) -> torch.Tensor:
        angles = (
            self.coarse_centers[:, :, None]
            * self.position_frequencies[None, None]
        )
        return torch.cat(
            (
                self.coarse_centers,
                torch.sin(angles).flatten(1),
                torch.cos(angles).flatten(1),
            ),
            dim=1,
        )

    def encode(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        geometry_points = torch.cat((points[..., :7], points[..., 10:13]), dim=-1)
        geometry_context = self.geometry_point_embed(geometry_points)
        geometry_latents = self.geometry_latents.expand(points.shape[0], -1, -1)
        geometry_latents = self.geometry_encoder_cross(
            geometry_latents, geometry_context
        )
        geometry_latents = self.geometry_latent_transformer(geometry_latents)

        appearance_context = self.appearance_point_embed(points)
        appearance_latents = self.appearance_latents.expand(
            points.shape[0], -1, -1
        )
        appearance_latents = self.appearance_encoder_cross(
            appearance_latents, appearance_context
        )
        appearance_latents = self.appearance_latent_transformer(
            appearance_latents
        )
        return {"geometry": geometry_latents, "appearance": appearance_latents}

    def decode(
        self,
        latents: dict[str, torch.Tensor],
        input_points: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        geometry_latents = latents["geometry"]
        appearance_latents = latents["appearance"]
        coarse = self.position_embed(self.position_features())
        coarse = coarse[None].expand(geometry_latents.shape[0], -1, -1)
        for block in self.coarse_decoder:
            coarse = block(coarse, geometry_latents)
        coarse = self.coarse_norm(coarse)
        coarse_logits = self.coarse_occupancy_head(coarse)[..., 0]

        children = coarse[:, :, None, :] + self.child_embeddings
        children = children + self.child_mlp(children)
        raw = self.child_head(children)
        fine_logits = coarse_logits[:, :, None] + raw[..., 0]
        fine_logits = fine_logits.reshape(geometry_latents.shape[0], -1)
        raw = raw.reshape(geometry_latents.shape[0], -1, raw.shape[-1])
        # Targets use canonical global (x, y, z) voxel flattening.  Decoder
        # children are naturally grouped by coarse cell, so reorder every
        # fine prediction before losses, metrics, export or rendering.
        fine_logits = fine_logits[:, self.global_to_hierarchical]
        raw = raw[:, self.global_to_hierarchical]
        fine_features = children.reshape(
            geometry_latents.shape[0], -1, children.shape[-1]
        )[:, self.global_to_hierarchical]
        quaternion = F.normalize(raw[..., 9:13], dim=-1, eps=1e-6)
        normal = F.normalize(raw[..., 13:16], dim=-1, eps=1e-6)
        log_count = self.count_head(geometry_latents.mean(dim=1))[..., 0]
        predicted_count = torch.expm1(
            log_count.clamp(math.log(32.0 + 1.0), math.log(len(self.fine_centers) + 1.0))
        )

        appearance_coarse = self.appearance_position_embed(
            self.position_features()
        )
        appearance_coarse = appearance_coarse[None].expand(
            appearance_latents.shape[0], -1, -1
        )
        for block in self.appearance_coarse_decoder:
            appearance_coarse = block(appearance_coarse, appearance_latents)
        appearance_coarse = self.appearance_coarse_norm(appearance_coarse)
        appearance_children = (
            appearance_coarse[:, :, None, :] + self.appearance_child_embeddings
        )
        appearance_children = appearance_children + self.appearance_child_mlp(
            appearance_children
        )
        rgb = self.rgb_head(appearance_children).reshape(
            appearance_latents.shape[0], -1, 3
        )
        rgb = rgb[:, self.global_to_hierarchical]
        appearance_features = appearance_children.reshape(
            appearance_latents.shape[0], -1, appearance_children.shape[-1]
        )[:, self.global_to_hierarchical]
        output = {
            "coarse_occupancy_logits": coarse_logits,
            "occupancy_logits": fine_logits,
            "predicted_log_count": log_count,
            "predicted_count": predicted_count,
            "density": F.softplus(raw[..., 1]),
            "xyz": self.fine_centers[None]
            + 0.5 * self.fine_voxel_size * torch.tanh(raw[..., 2:5]),
            "log_scale": -9.0 + 8.0 * torch.sigmoid(raw[..., 5:8]),
            "opacity": torch.sigmoid(raw[..., 8:9]),
            "rgb": torch.sigmoid(rgb),
            "quaternion": quaternion,
            "normal": normal,
        }
        if self.dense_decoder_mode == "surface_split":
            if input_points is None:
                raise ValueError("surface_split decoder requires input object points")
            output.update(
                self.decode_surface_split_dense(
                    input_points,
                    geometry_latents,
                    appearance_latents,
                )
            )
        elif self.dense_slots_per_anchor > 0:
            output.update(
                self.decode_dense(
                    fine_logits,
                    output,
                    fine_features,
                    appearance_features,
                    geometry_latents,
                )
            )
        return output

    def decode_surface_split_dense(
        self,
        input_points: torch.Tensor,
        geometry_latents: torch.Tensor,
        appearance_latents: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Decode missing surfaces with object queries and Gaussian splitting.

        Query roots come directly from the visible object surface.  Every
        deeper candidate is an explicit +/- split of a larger parent: its
        centre moves along a learned direction while its scale is reduced.
        All tree levels remain candidates so the global count predictor may
        retain a large Gaussian or replace it with progressively finer ones.
        """

        batch, point_count, _ = input_points.shape
        query_count = min(self.surface_query_count, point_count)
        query_index = torch.linspace(
            0, point_count - 1, query_count, device=input_points.device
        ).round().long()
        points = input_points[:, query_index]
        geometry_input = torch.cat((points[..., :7], points[..., 10:13]), dim=-1)
        geometry_query = self.geometry_point_embed(geometry_input)
        appearance_query = self.appearance_point_embed(points)
        geometry_query = self.surface_geometry_cross(
            geometry_query, geometry_latents
        )
        appearance_query = self.surface_appearance_cross(
            appearance_query, appearance_latents
        )
        geometry_feature = self.surface_geometry_project(
            self.surface_geometry_norm(geometry_query)
        )
        appearance_feature = self.surface_appearance_project(
            self.surface_appearance_norm(appearance_query)
        )

        root = self.surface_root_geometry(geometry_feature)
        root_xyz = points[..., :3] + 0.85 * torch.tanh(root[..., :3])
        root_log_scale = (points[..., 3:6] + 0.75 * torch.tanh(root[..., 3:6])).clamp(-9.0, 1.0)
        root_opacity = torch.sigmoid(
            torch.logit(points[..., 6:7].clamp(1e-5, 1.0 - 1e-5))
            + root[..., 6:7]
        )
        identity_quaternion = torch.zeros(
            (*root.shape[:2], 4), device=root.device, dtype=root.dtype
        )
        identity_quaternion[..., 0] = 1.0
        root_quaternion = F.normalize(
            identity_quaternion + 0.25 * root[..., 7:11], dim=-1, eps=1e-6
        )
        root_normal = F.normalize(
            points[..., 10:13] + 0.25 * root[..., 11:14], dim=-1, eps=1e-6
        )
        root_rgb = torch.sigmoid(
            torch.logit(points[..., 7:10].clamp(1e-5, 1.0 - 1e-5))
            + self.surface_root_appearance(appearance_feature)
        )
        root_score = root[..., 14]

        node_xyz = [root_xyz]
        node_log_scale = [root_log_scale]
        node_opacity = [root_opacity]
        node_rgb = [root_rgb]
        node_quaternion = [root_quaternion]
        node_normal = [root_normal]
        node_score = [root_score]
        node_level = [torch.zeros_like(root_score, dtype=torch.long)]

        parent_geometry_feature = geometry_feature
        parent_appearance_feature = appearance_feature
        parent_xyz = root_xyz
        parent_log_scale = root_log_scale
        parent_opacity = root_opacity
        parent_rgb = root_rgb
        parent_quaternion = root_quaternion
        parent_normal = root_normal
        parent_score = root_score
        signs = torch.tensor(
            [-1.0, 1.0], device=root.device, dtype=root.dtype
        ).view(1, 1, 2, 1)

        for level in range(self.split_levels):
            conditioned = (
                parent_geometry_feature
                + self.split_level_embeddings[level][None, None]
            )
            split = self.split_geometry_mlps[level](conditioned)
            appearance_split = self.split_appearance_mlps[level](
                parent_appearance_feature
                + self.split_level_embeddings[level][None, None]
            )
            feature_delta = torch.tanh(split[..., : self.dense_local_dim])
            offset = self.dense_local_dim
            direction = F.normalize(
                split[..., offset : offset + 3], dim=-1, eps=1e-6
            )
            fraction = 0.12 + 0.38 * torch.sigmoid(split[..., offset + 3 : offset + 4])
            shrink = 0.18 + 0.62 * torch.sigmoid(
                split[..., offset + 4 : offset + 7]
            )
            quaternion_delta = split[..., offset + 7 : offset + 11]
            normal_delta = split[..., offset + 11 : offset + 14]
            split_priority = torch.tanh(split[..., offset + 14])

            parent_extent = torch.exp(parent_log_scale).amax(dim=-1, keepdim=True)
            child_xyz = (
                parent_xyz[:, :, None, :]
                + signs * direction[:, :, None, :] * parent_extent[:, :, None, :] * fraction[:, :, None, :]
            )
            child_log_scale = (
                parent_log_scale[:, :, None, :] - shrink[:, :, None, :]
            ).expand(-1, -1, 2, -1)
            # Alpha-conserving binary split: two overlapping children recover
            # the parent opacity before their centres separate.
            child_opacity_value = 1.0 - torch.sqrt(
                (1.0 - parent_opacity).clamp_min(1e-6)
            )
            child_opacity = child_opacity_value[:, :, None, :].expand(-1, -1, 2, -1)
            child_quaternion = F.normalize(
                parent_quaternion[:, :, None, :]
                + 0.15 * signs * quaternion_delta[:, :, None, :],
                dim=-1,
                eps=1e-6,
            )
            child_normal = F.normalize(
                parent_normal[:, :, None, :]
                + 0.20 * signs * normal_delta[:, :, None, :],
                dim=-1,
                eps=1e-6,
            )

            appearance_delta = torch.tanh(
                appearance_split[..., self.dense_local_dim : self.dense_local_dim + 3]
            )
            child_rgb = torch.sigmoid(
                torch.logit(parent_rgb.clamp(1e-5, 1.0 - 1e-5))[:, :, None, :]
                + 0.25 * signs * appearance_delta[:, :, None, :]
            )
            scale_priority = torch.sigmoid(
                parent_log_scale.amax(dim=-1) + 4.0
            )
            child_score = (
                parent_score
                + split_priority
                + 0.35 * scale_priority
                - 0.12 * float(level + 1)
            )[:, :, None].expand(-1, -1, 2)
            child_score = child_score + signs[..., 0] * 1e-4

            child_geometry_feature = (
                parent_geometry_feature[:, :, None, :]
                + feature_delta[:, :, None, :]
                + 0.05 * signs * self.split_level_embeddings[level][None, None, None]
            )
            appearance_feature_delta = torch.tanh(
                appearance_split[..., : self.dense_local_dim]
            )
            child_appearance_feature = (
                parent_appearance_feature[:, :, None, :]
                + appearance_feature_delta[:, :, None, :]
                + 0.05 * signs * self.split_level_embeddings[level][None, None, None]
            )

            def flatten_children(value: torch.Tensor) -> torch.Tensor:
                return value.reshape(batch, -1, value.shape[-1])

            parent_geometry_feature = flatten_children(child_geometry_feature)
            parent_appearance_feature = flatten_children(child_appearance_feature)
            parent_xyz = flatten_children(child_xyz)
            parent_log_scale = flatten_children(child_log_scale)
            parent_opacity = flatten_children(child_opacity)
            parent_rgb = flatten_children(child_rgb)
            parent_quaternion = flatten_children(child_quaternion)
            parent_normal = flatten_children(child_normal)
            parent_score = child_score.reshape(batch, -1)

            node_xyz.append(parent_xyz)
            node_log_scale.append(parent_log_scale)
            node_opacity.append(parent_opacity)
            node_rgb.append(parent_rgb)
            node_quaternion.append(parent_quaternion)
            node_normal.append(parent_normal)
            node_score.append(parent_score)
            node_level.append(
                torch.full_like(parent_score, level + 1, dtype=torch.long)
            )

        candidate_xyz = torch.cat(node_xyz, dim=1)
        candidate_log_scale = torch.cat(node_log_scale, dim=1)
        candidate_opacity = torch.cat(node_opacity, dim=1)
        candidate_rgb = torch.cat(node_rgb, dim=1)
        candidate_quaternion = torch.cat(node_quaternion, dim=1)
        candidate_normal = torch.cat(node_normal, dim=1)
        candidate_score = torch.cat(node_score, dim=1)
        candidate_level = torch.cat(node_level, dim=1)
        candidate_count = candidate_score.shape[1]
        configured_capacity = self.dense_output_count or candidate_count
        maximum_output_count = min(configured_capacity, candidate_count)

        dense_log_count = self.dense_count_head(
            geometry_latents.mean(dim=1)
        )[..., 0]
        raw_count = torch.expm1(
            dense_log_count.clamp(
                math.log(float(self.dense_min_output_count) + 1.0),
                math.log(float(maximum_output_count) + 1.0),
            )
        )
        presence_logit = self.dense_presence_head(
            geometry_latents.mean(dim=1)
        )[..., 0]
        presence_probability = torch.sigmoid(presence_logit)
        dense_predicted_count = presence_probability * raw_count
        active_count = torch.where(
            presence_probability >= 0.5,
            raw_count.round().long(),
            torch.zeros_like(raw_count, dtype=torch.long),
        )
        selected = torch.topk(
            candidate_score, maximum_output_count, dim=1
        ).indices
        dense_valid_mask = (
            torch.arange(maximum_output_count, device=input_points.device)[None]
            < active_count[:, None]
        )

        def select(value: torch.Tensor) -> torch.Tensor:
            trailing = value.shape[2:]
            index = selected.reshape(batch, maximum_output_count, *([1] * len(trailing)))
            return torch.gather(
                value,
                1,
                index.expand(batch, maximum_output_count, *trailing),
            )

        return {
            "dense_score": torch.gather(candidate_score, 1, selected),
            "dense_predicted_log_count": dense_log_count,
            "dense_predicted_count": dense_predicted_count,
            "dense_presence_logit": presence_logit,
            "dense_presence_probability": presence_probability,
            "dense_valid_mask": dense_valid_mask,
            "dense_anchor_index": selected,
            "dense_split_level": torch.gather(candidate_level, 1, selected),
            "dense_xyz": select(candidate_xyz),
            "dense_log_scale": select(candidate_log_scale),
            "dense_opacity": select(candidate_opacity),
            "dense_rgb": select(candidate_rgb),
            "dense_quaternion": select(candidate_quaternion),
            "dense_normal": select(candidate_normal),
        }

    def decode_dense(
        self,
        fine_logits: torch.Tensor,
        anchors: dict[str, torch.Tensor],
        geometry_features: torch.Tensor,
        appearance_features: torch.Tensor,
        geometry_latents: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Expand high-confidence anchors into a fixed dense Gaussian budget."""

        batch, voxel_count = fine_logits.shape
        anchor_budget = min(self.dense_anchor_budget, voxel_count)
        anchor_index = torch.topk(fine_logits, anchor_budget, dim=1).indices

        def gather(value: torch.Tensor) -> torch.Tensor:
            trailing = value.shape[2:]
            index = anchor_index.reshape(batch, anchor_budget, *([1] * len(trailing)))
            return torch.gather(
                value,
                1,
                index.expand(batch, anchor_budget, *trailing),
            )

        geometry_anchor = gather(geometry_features)
        appearance_anchor = gather(appearance_features)
        geometry_local = (
            self.dense_geometry_anchor(geometry_anchor)[:, :, None, :]
            + self.dense_slot_embeddings
        )
        appearance_local = (
            self.dense_appearance_anchor(appearance_anchor)[:, :, None, :]
            + self.dense_slot_embeddings
        )
        local = self.dense_geometry_mlp(geometry_local)
        color_delta = self.dense_appearance_mlp(appearance_local)

        base_xyz = gather(anchors["xyz"])[:, :, None, :]
        base_scale = gather(anchors["log_scale"])[:, :, None, :]
        base_opacity = gather(anchors["opacity"])[:, :, None, :]
        base_quaternion = gather(anchors["quaternion"])[:, :, None, :]
        base_normal = gather(anchors["normal"])[:, :, None, :]
        base_rgb = gather(anchors["rgb"])[:, :, None, :]
        base_density = gather(anchors["density"][:, :, None])[:, :, 0]
        base_logits = torch.gather(fine_logits, 1, anchor_index)

        dense_xyz = base_xyz + 0.5 * self.fine_voxel_size * torch.tanh(local[..., :3])
        dense_scale = (base_scale + 0.75 * torch.tanh(local[..., 3:6])).clamp(-9.0, 1.0)
        opacity_logit = torch.logit(base_opacity.clamp(1e-5, 1.0 - 1e-5))
        dense_opacity = torch.sigmoid(opacity_logit + local[..., 6:7])
        dense_quaternion = F.normalize(
            base_quaternion + 0.25 * local[..., 7:11], dim=-1, eps=1e-6
        )
        dense_normal = F.normalize(
            base_normal + 0.25 * local[..., 11:14], dim=-1, eps=1e-6
        )
        rgb_logit = torch.logit(base_rgb.clamp(1e-5, 1.0 - 1e-5))
        dense_rgb = torch.sigmoid(rgb_logit + color_delta)

        # Density controls how many local slots survive the global fixed
        # budget.  The monotonically increasing slot penalty makes allocation
        # deterministic and prevents all anchors from spawning every slot.
        slot_rank = torch.linspace(
            0.0,
            1.0,
            self.dense_slots_per_anchor,
            device=fine_logits.device,
            dtype=fine_logits.dtype,
        )
        candidate_score = (
            base_logits[:, :, None]
            + torch.log1p(base_density.clamp_min(0.0))[:, :, None]
            - slot_rank[None, None, :]
        )
        candidate_count = anchor_budget * self.dense_slots_per_anchor
        maximum_output_count = min(self.dense_output_count, candidate_count)
        dense_log_count = self.dense_count_head(
            geometry_latents.mean(dim=1)
        )[..., 0]
        dense_predicted_count = torch.expm1(
            dense_log_count.clamp(
                math.log(float(self.dense_min_output_count) + 1.0),
                math.log(float(maximum_output_count) + 1.0),
            )
        )
        selected = torch.topk(
            candidate_score.flatten(1), maximum_output_count, dim=1
        ).indices
        dense_valid_mask = (
            torch.arange(maximum_output_count, device=fine_logits.device)[None]
            < dense_predicted_count.round().long()[:, None]
        )

        def select(value: torch.Tensor) -> torch.Tensor:
            flat = value.reshape(batch, candidate_count, value.shape[-1])
            return torch.gather(
                flat, 1, selected[:, :, None].expand(-1, -1, value.shape[-1])
            )

        return {
            "dense_score": torch.gather(candidate_score.flatten(1), 1, selected),
            "dense_predicted_log_count": dense_log_count,
            "dense_predicted_count": dense_predicted_count,
            "dense_valid_mask": dense_valid_mask,
            "dense_anchor_index": torch.gather(
                anchor_index[:, :, None]
                .expand(-1, -1, self.dense_slots_per_anchor)
                .reshape(batch, candidate_count),
                1,
                selected,
            ),
            "dense_xyz": select(dense_xyz),
            "dense_log_scale": select(dense_scale),
            "dense_opacity": select(dense_opacity),
            "dense_rgb": select(dense_rgb),
            "dense_quaternion": select(dense_quaternion),
            "dense_normal": select(dense_normal),
        }

    def forward(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.decode(self.encode(points), points)

