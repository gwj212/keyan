from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="dl3dv",
    preferred_image_dirs=("images", "images_2", "images_4", "images_8", "rgb"),
    path_hints=("/images_", "/rgb/"),
    description="DL3DV released frames or COLMAP image directories",
)
