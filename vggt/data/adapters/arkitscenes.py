from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="arkitscenes",
    preferred_image_dirs=("lowres_wide", "highres_wide", "rgb", "images"),
    path_hints=("lowres_wide", "highres_wide"),
    description="ARKitScenes raw RGB frames grouped by capture",
)
