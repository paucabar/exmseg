"""
Prepare training data for exmseg.

Each data directory must contain:
  image.tif        — 3D grayscale volume (ZYX), any numeric dtype
  labels/
    <organelle>.tif — one file per class; binary or instance labels (any nonzero → foreground)

Classes are assigned indices 1, 2, 3, ... in alphabetical order of filename.

Usage:
  python scripts/prepare_data.py \\
      --data_dirs data/exm_sample1 data/exm_sample2 \\
      --output_dir prepared_data \\
      --n_patches 400 --seed 42
"""

import argparse
from pathlib import Path

from exmseg.data_preparation.data_preparation import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description="Prepare exmseg training data")
    parser.add_argument("--data_dirs", nargs="+", required=True,
                        help="One or more dataset directories (each with image.tif + labels/)")
    parser.add_argument("--output_dir", default="prepared_data",
                        help="Output directory for train_tiles/ and val_tiles/")
    parser.add_argument("--n_patches", type=int, default=400,
                        help="Number of patches to extract per volume (default: 400)")
    parser.add_argument("--patch_depth", type=int, default=16)
    parser.add_argument("--patch_height", type=int, default=128)
    parser.add_argument("--patch_width", type=int, default=128)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = prepare_dataset(
        data_dirs=[Path(d) for d in args.data_dirs],
        output_dir=Path(args.output_dir),
        n_patches_per_volume=args.n_patches,
        patch_depth=args.patch_depth,
        patch_height=args.patch_height,
        patch_width=args.patch_width,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    print(f"\nClasses (1-indexed): {config['class_names']}")
    print(f"n_classes (incl. background): {config['n_classes']}")
    print("Done.")


if __name__ == "__main__":
    main()
