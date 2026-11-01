from .base import DatasetAdapter

ADAPTER = DatasetAdapter(
    name="scannetpp",
    preferred_image_dirs=("resized_images", "undistorted_images", "images", "rgb"),
    path_hints=("/dslr/", "/iphone/rgb/"),
    description="ScanNet++ DSLR 2MP/resized image layout",
)
