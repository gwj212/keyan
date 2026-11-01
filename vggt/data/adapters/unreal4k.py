from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="unreal4k",
    preferred_image_dirs=("left", "right", "image_0", "image_1", "rgb", "images"),
    path_hints=("/cam0/", "/cam1/", "/left/", "/right/"),
    description="UnrealStereo4K left/right camera streams",
)
