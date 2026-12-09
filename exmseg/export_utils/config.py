from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class BioimageioExportConfig:
    model_path: str                     # path to best_weights_model.pth
    model_name: str                     # name in the bioimageio package
    model_version: str                  # e.g. "0.1.0"
    test_image_path: str                # raw TIFF (ZYX or ZCYX, channel 0) to cut the test tensor from
    output_dir: str                     # directory for the exported package files
    pixel_size_xy: float                # µm per pixel in XY (of the training data)
    pixel_size_z: float                 # µm per slice in Z (of the training data)
    n_classes: int                      # total classes including background
    class_names: List[str]              # foreground class names (length = n_classes - 1)
    test_crop: Optional[List[int]] = None   # [z0, y0, x0, dz, dy, dx]; None = centred 16x512x512
    citation_text: Optional[str] = None
    citation_doi: Optional[str] = None
    author_names: List[str] = field(default_factory=lambda: ["Pau Carrillo-Barberà"])
    license_id: str = "CC-BY-4.0"
    git_repo: str = "https://github.com/paucabar/exmseg"
    validate: bool = False
