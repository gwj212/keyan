from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="blendedmvs",
    preferred_image_dirs=("blended_images", "images", "cams"),
    path_hints=("/blended_images/",),
    description="BlendedMVS/BlendedMVG low-resolution scene images",
)
