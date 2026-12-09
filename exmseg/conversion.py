"""Convert QuPath per-slice z-stack exports into exmseg's per-sample data layout.

Input (one organelle per export, see README "Preparing your own data"):

    <labels_dir>/<sample>_z000.ome.tif, <sample>_z001.ome.tif, ...
        label values: 0 = background, 1 = interior, [border_value = border]
    <images_dir>/<sample>_z000.ome.tif, ...
        paired raw image at the same downsample (channel 0 is used if multi-channel)
    <raw_dir>/<sample>.tif
        native-resolution ImageJ TIFF of the same image, used ONLY to read the
        voxel calibration (QuPath exports do not carry the Z spacing in ImageJ metadata)

Output, one folder per sample (``slugify(sample)``):

    <output_dir>/<slug>/image.tif               3D (Z, Y, X), calibrated ImageJ TIFF
    <output_dir>/<slug>/labels/01_interior.tif  binary
    <output_dir>/<slug>/labels/02_border.tif    binary (only if border_value is given)

The 01_/02_ prefixes matter: data preparation assigns class indices in
alphabetical order of the label file names, so interior = 1 and border = 2.

Image and label must come from the same export so they stay pixel-aligned at
any downsample (replicating QuPath's resampling in Python would be fragile).
"""
import re
from pathlib import Path

import numpy as np
import tifffile

from exmseg.io import read_imagej_scale, write_imagej_volume

SLICE_RE = re.compile(r"^(.*)_z(\d+)\.ome\.tif$")


def slugify(name: str) -> str:
    """Lower-case ``name`` and replace runs of non-alphanumerics with ``_``."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_samples(labels_dir: Path) -> dict[str, list[Path]]:
    """Group ``<sample>_z###.ome.tif`` files in ``labels_dir`` by sample name."""
    samples: dict[str, list[Path]] = {}
    for f in labels_dir.glob("*.ome.tif"):
        m = SLICE_RE.match(f.name)
        if not m:
            print(f"  Skipping unrecognised file: {f.name}")
            continue
        samples.setdefault(m.group(1), []).append(f)
    return samples


def stack_slices(slice_files: list[Path], channel0_only: bool) -> np.ndarray:
    """Stack per-slice TIFFs in z-index order into a (Z, Y, X) array."""
    def z_index(f: Path) -> int:
        return int(SLICE_RE.match(f.name).group(2))

    slice_files = sorted(slice_files, key=z_index)
    slices = []
    for f in slice_files:
        arr = tifffile.imread(str(f))
        if channel0_only and arr.ndim == 3:  # (C, Y, X) -> channel 0 (NHS ester)
            arr = arr[0]
        slices.append(arr)
    return np.stack(slices, axis=0)


def convert_qupath_export(
    labels_dir: Path,
    images_dir: Path,
    raw_dir: Path,
    downsample: float,
    output_dir: Path,
    border_value: int | None = None,
):
    """Convert every sample found in ``labels_dir`` (see module docstring)."""
    labels_dir, images_dir, raw_dir, output_dir = map(Path, (labels_dir, images_dir, raw_dir, output_dir))
    samples = find_samples(labels_dir)
    print(f"Found {len(samples)} sample(s) in {labels_dir}")

    for sample_name, label_slice_files in samples.items():
        image_slice_files = [images_dir / f.name for f in label_slice_files]
        missing = [f for f in image_slice_files if not f.exists()]
        if missing:
            print(f"  SKIP '{sample_name}': {len(missing)} missing paired image slice(s)")
            continue

        semantic = stack_slices(label_slice_files, channel0_only=False).astype(np.uint8)
        image = stack_slices(image_slice_files, channel0_only=True)

        if image.shape != semantic.shape:
            print(f"  SKIP '{sample_name}': shape mismatch image={image.shape} vs labels={semantic.shape}")
            continue

        raw_path = raw_dir / f"{sample_name}.tif"
        if not raw_path.exists():
            print(f"  SKIP '{sample_name}': no native raw file at {raw_path} (needed for calibration)")
            continue
        native_xy_um, z_spacing_um = read_imagej_scale(raw_path)
        xy_pixel_um = native_xy_um * downsample

        out_dir = output_dir / slugify(sample_name)
        sample_labels_dir = out_dir / "labels"
        sample_labels_dir.mkdir(parents=True, exist_ok=True)

        write_imagej_volume(out_dir / "image.tif", image, xy_pixel_um, z_spacing_um)

        interior = (semantic == 1).astype(np.uint8)
        # photometric set explicitly: tifffile would store a 3- or 4-slice volume as RGB(A)
        tifffile.imwrite(str(sample_labels_dir / "01_interior.tif"), interior, photometric="minisblack")
        counts_msg = f"interior={int(interior.sum())}"

        if border_value is not None:
            border = (semantic == border_value).astype(np.uint8)
            tifffile.imwrite(str(sample_labels_dir / "02_border.tif"), border, photometric="minisblack")
            counts_msg += f" border={int(border.sum())}"

        print(f"  '{sample_name}' -> {out_dir}  shape={image.shape}  "
              f"xy={xy_pixel_um:.5f}um/px (native {native_xy_um:.5f} x {downsample})  {counts_msg}")
