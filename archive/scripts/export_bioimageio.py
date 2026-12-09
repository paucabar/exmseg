"""
Export a trained exmseg model to BioImage.IO format.

Usage:
  python scripts/export_bioimageio.py \\
      --model_path runs/exm_run1/best_weights_model.pth \\
      --test_tile_path prepared_data/train_tiles/exm_sample1_train_0000.npy \\
      --output_dir bioimageio_model \\
      --model_name exmseg --model_version 0.1.0 \\
      --pixel_size_xy 0.0644 --pixel_size_z 0.3248
"""

import argparse
import json
from pathlib import Path

from exmseg.export_utils.config import BioimageioExportConfig
from exmseg.export_utils.create_bioimageio_model import export_bioimageio


def main():
    parser = argparse.ArgumentParser(description="Export exmseg model to BioImage.IO format")

    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to best_weights_model.pth")
    parser.add_argument("--test_tile_path", type=str, required=True,
                        help="Path to a single .npy tile (used for test tensors and cover image)")
    parser.add_argument("--output_dir", type=str, default="bioimageio_model")
    parser.add_argument("--model_name", type=str, default="exmseg")
    parser.add_argument("--model_version", type=str, default="0.1.0")
    parser.add_argument("--pixel_size_xy", type=float, default=0.0644,
                        help="XY pixel size in µm (default: 0.0644)")
    parser.add_argument("--pixel_size_z", type=float, default=0.3248,
                        help="Z voxel size in µm (default: 0.3248)")
    parser.add_argument("--n_classes", type=int, default=None,
                        help="Total classes incl. background (auto-detected from data_config.json)")
    parser.add_argument("--class_names", nargs="+", default=None,
                        help="Foreground class names (auto-detected if omitted)")
    parser.add_argument("--citation_text", type=str, default=None)
    parser.add_argument("--citation_doi", type=str, default=None)
    parser.add_argument("--author_names", nargs="+",
                        default=["Pau Carrillo-Barberà"])
    parser.add_argument("--license_id", type=str, default="CC-BY-4.0")
    parser.add_argument("--validate", action="store_true",
                        help="Run bioimageio.core model validation after export")

    args = parser.parse_args()

    # Auto-detect n_classes and class_names from data_config.json alongside the tile
    n_classes = args.n_classes
    class_names = args.class_names
    if n_classes is None or class_names is None:
        tile_path = Path(args.test_tile_path)
        # tile is in <prepared_data>/train_tiles/ → look for data_config.json two levels up
        for parent in [tile_path.parent.parent, tile_path.parent]:
            cfg_path = parent / "data_config.json"
            if cfg_path.exists():
                with open(cfg_path) as f:
                    data_cfg = json.load(f)
                if n_classes is None:
                    n_classes = data_cfg["n_classes"]
                if class_names is None:
                    class_names = data_cfg["class_names"]
                print(f"Auto-detected from {cfg_path}: n_classes={n_classes}, classes={class_names}")
                break
        if n_classes is None:
            raise ValueError("--n_classes is required when data_config.json cannot be found")
        if class_names is None:
            class_names = [f"class_{i}" for i in range(1, n_classes)]

    config = BioimageioExportConfig(
        model_path=args.model_path,
        model_name=args.model_name,
        model_version=args.model_version,
        test_tile_path=args.test_tile_path,
        output_dir=args.output_dir,
        pixel_size_xy=args.pixel_size_xy,
        pixel_size_z=args.pixel_size_z,
        n_classes=n_classes,
        class_names=class_names,
        citation_text=args.citation_text,
        citation_doi=args.citation_doi,
        author_names=args.author_names,
        license_id=args.license_id,
        validate=args.validate,
    )

    export_bioimageio(config)


if __name__ == "__main__":
    main()
