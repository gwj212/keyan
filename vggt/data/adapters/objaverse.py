from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="objaverse",
    preferred_image_dirs=("images", "rgb", "renders"),
    path_hints=("/render", "/rgb/"),
    description="Locally rendered Objaverse UID directories",
)
