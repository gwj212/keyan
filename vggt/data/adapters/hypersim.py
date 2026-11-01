from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="hypersim",
    preferred_image_dirs=("scene_cam_00_final_preview", "images"),
    path_hints=("_final_preview", ".color"),
    description="Hypersim per-camera final-preview RGB sequences",
)
