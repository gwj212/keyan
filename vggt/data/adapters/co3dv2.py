from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="co3dv2",
    preferred_image_dirs=("images",),
    path_hints=("/images/",),
    description="CO3Dv2 category/sequence/images layout",
)
