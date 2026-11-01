from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="wildrgbd",
    preferred_image_dirs=("rgb", "images", "color"),
    path_hints=("/rgb/", "/color/"),
    description="WildRGB-D RGB video sequences",
)
