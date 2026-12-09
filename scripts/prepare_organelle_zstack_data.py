"""
Convert a PAIRED per-slice image+label z-stack export (one organelle at a
time, own downsample) into exmseg's per-sample training data format.

Unlike `prepare_exmseg_data.py` (which combines mito+nucleus from one shared
z-stack export at downsample=1.0, and reads the raw image from a SEPARATE
native-resolution raw_dir), this script expects the raw image to come from a
PAIRED export at the SAME downsample as the labels -- this is what makes
per-organelle downsampling possible at all: the image and label must be
pixel-aligned regardless of downsample factor, and replicating QuPath's own
resampling in Python would be fragile (same reasoning already applied in
exmseg-2d's export pipeline).

Input (per-slice, one organelle):
    <labels_dir>/<sample>_z000.ome.tif, _z001.ome.tif, ...
        values: 0=background, 1=interior, [2=border, mito only]
    <images_dir>/<sample>_z000.ome.tif, ...
        paired raw image at the same downsample (channel 0 = NHS if multi-channel)

Output, per volume:
    <output_dir>/<slug>/image.tif           -- 3D grayscale (Z, Y, X)
    <output_dir>/<slug>/labels/01_interior.tif  -- binary
    <output_dir>/<slug>/labels/02_border.tif    -- binary (only if border_value given)
(filenames are prefixed 01_/02_ so data_preparation.py's alphabetical
class-index assignment gives interior=1, border=2, matching exmseg2d's
existing convention -- "border" would otherwise sort before "interior".)
For a single-class organelle (no border, e.g. nucleus), only 01_interior.tif
is written, so it becomes the sole class (index 1), same as today's
`nucleus.tif` in the combined pipeline.

Scale metadata: QuPath's own .ome.tif exports write XResolution with
ResolutionUnit=3 (centimeter, standard TIFF convention) -- reading that
directly with this codebase's `read_imagej_scale()` (which assumes
ResolutionUnit=1/none, as the native ImageJ-hyperstack raw-tif files use)
would silently misreport pixel size by 10^4x. To sidestep that, this script
reads the correct native-resolution scale from --raw_dir (same convention
`prepare_exmseg_data.py` already uses successfully) and multiplies by
--downsample to get the correct calibration for the paired-export images,
rather than trusting scale metadata on the QuPath export itself.

Usage:
    python scripts/prepare_organelle_zstack_data.py \\
        --labels_dir D:\\...\\export_semantic_nucleus_2d_ds3\\nucleus\\labels \\
        --images_dir D:\\...\\export_semantic_nucleus_2d_ds3\\nucleus\\images \\
        --raw_dir D:\\gitrepos\\mito-exm-render\\data_tom20\\raw-tif \\
        --downsample 3.0 \\
        --output_dir D:\\gitrepos\\exmseg\\data\\nucleus_3d_ds3
"""
import argparse
import re
from pathlib import Path

import numpy as np
import tifffile

SLICE_RE = re.compile(r"^(.*)_z(\d+)\.ome\.tif$")


def read_imagej_scale(image_path: str | Path) -> tuple[float, float]:
    """Return (xy_pixel_um, z_spacing_um) -- only valid for ResolutionUnit=1
    (none) files, i.e. the native ImageJ-hyperstack raw-tif convention. Do
    NOT call this on a QuPath .ome.tif export directly (see module docstring)."""
    with tifffile.TiffFile(image_path) as t:
        meta = t.imagej_metadata or {}
        z_spacing = float(meta.get("spacing", 1.0))
        xy_res_tag = t.pages[0].tags.get("XResolution")
        if xy_res_tag is not None:
            num, den = xy_res_tag.value
            xy_pixel_um = den / num
        else:
            xy_pixel_um = 1.0
    return xy_pixel_um, z_spacing


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_samples(labels_dir: Path) -> dict[str, list[Path]]:
    samples: dict[str, list[Path]] = {}
    for f in labels_dir.glob("*.ome.tif"):
        m = SLICE_RE.match(f.name)
        if not m:
            print(f"  Skipping unrecognised file: {f.name}")
            continue
        samples.setdefault(m.group(1), []).append(f)
    return samples


def stack_slices(slice_files: list[Path], channel0_only: bool) -> np.ndarray:
    def z_index(f: Path) -> int:
        return int(SLICE_RE.match(f.name).group(2))

    slice_files = sorted(slice_files, key=z_index)
    slices = []
    for f in slice_files:
        arr = tifffile.imread(str(f))
        if channel0_only and arr.ndim == 3:  # (C, Y, X) -> channel 0 (NHS)
            arr = arr[0]
        slices.append(arr)
    return np.stack(slices, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Convert a paired per-organelle z-stack export to exmseg training data")
    parser.add_argument("--labels_dir", type=Path, required=True)
    parser.add_argument("--images_dir", type=Path, required=True)
    parser.add_argument("--raw_dir", type=Path, required=True,
                         help="Native-resolution raw-tif dir, used ONLY to read correct scale metadata")
    parser.add_argument("--downsample", type=float, required=True,
                         help="Downsample factor used for this organelle's export (multiplies the native xy scale)")
    parser.add_argument("--border_value", type=int, default=None,
                         help="Label value for the border class, if present (mito only). Omit for a plain single-class organelle.")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    samples = find_samples(args.labels_dir)
    print(f"Found {len(samples)} sample(s) in {args.labels_dir}")

    for sample_name, label_slice_files in samples.items():
        image_slice_files = [args.images_dir / f.name for f in label_slice_files]
        missing = [f for f in image_slice_files if not f.exists()]
        if missing:
            print(f"  SKIP '{sample_name}': {len(missing)} missing paired image slice(s)")
            continue

        semantic = stack_slices(label_slice_files, channel0_only=False).astype(np.uint8)
        image = stack_slices(image_slice_files, channel0_only=True)

        if image.shape != semantic.shape:
            print(f"  SKIP '{sample_name}': shape mismatch image={image.shape} vs labels={semantic.shape}")
            continue

        raw_path = args.raw_dir / f"{sample_name}.tif"
        if not raw_path.exists():
            print(f"  SKIP '{sample_name}': no native raw file at {raw_path} (needed for scale)")
            continue
        native_xy_um, z_spacing_um = read_imagej_scale(raw_path)
        xy_pixel_um = native_xy_um * args.downsample

        slug = slugify(sample_name)
        out_dir = args.output_dir / slug
        labels_dir = out_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)

        tifffile.imwrite(
            str(out_dir / "image.tif"), image,
            imagej=True,
            resolution=(1 / xy_pixel_um, 1 / xy_pixel_um),
            metadata={"spacing": z_spacing_um, "unit": "um", "axes": "ZYX"},
        )

        interior = (semantic == 1).astype(np.uint8)
        tifffile.imwrite(str(labels_dir / "01_interior.tif"), interior)
        n_interior = int(interior.sum())
        counts_msg = f"interior={n_interior}"

        if args.border_value is not None:
            border = (semantic == args.border_value).astype(np.uint8)
            tifffile.imwrite(str(labels_dir / "02_border.tif"), border)
            counts_msg += f" border={int(border.sum())}"

        print(f"  '{sample_name}' -> {out_dir}  shape={image.shape}  "
              f"xy={xy_pixel_um:.5f}um/px (native {native_xy_um:.5f} x {args.downsample})  {counts_msg}")

    print("Done.")


if __name__ == "__main__":
    main()
