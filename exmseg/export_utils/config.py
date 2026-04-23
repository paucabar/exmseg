from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class BioimageioExportConfig:
    model_path: str                     # path to best_weights_model.pth
    model_name: str                     # name in the bioimageio package
    model_version: str                  # e.g. "0.1.0"
    test_tile_path: str                 # path to a single .npy tile (for test tensors and cover)
    output_dir: str                     # directory for the exported package files
    pixel_size_xy: float                # µm per pixel in XY
    pixel_size_z: float                 # µm per slice in Z
    n_classes: int                      # total classes including background
    class_names: List[str]              # foreground class names (length = n_classes - 1)
    readme_text: Optional[str] = None
    citation_text: Optional[str] = None
    citation_doi: Optional[str] = None
    author_names: List[str] = field(default_factory=lambda: ["Your Name"])
    license_id: str = "CC-BY-4.0"
    validate: bool = False
