"""
Convert QuPath semantic-label z-stack exports into exmseg's training data format.

QuPath export (per volume, flat folder, all samples mixed):
    <labels_dir>/<sample>_z000.ome.tif, _z001.ome.tif, ...
    values: 0=background, 1=Mitochondria, 2=Nucleus

Raw volumes (one 3D TIF per sample, 1 or 2 channels — channel 0 is always NHS):
    <raw_dir>/<sample>.tif

Produces, per volume:
    <output_dir>/<slug>/image.tif       — 3D grayscale (Z, Y, X)
    <output_dir>/<slug>/labels/mito.tif     — binary (any nonzero = foreground)
    <output_dir>/<slug>/labels/nucleus.tif  — binary

Usage:
    python scripts/prepare_exmseg_data.py \\
        --labels_dir D:\\gitrepos\\mito-exm-render\\data_tom20\\qppjct_nhs_tom20_annotations\\export_semantic\\labels \\
        --raw_dir D:\\gitrepos\\mito-exm-render\\data_tom20\\raw-tif \\
        --output_dir D:\\gitrepos\\exmseg\\data\\exmseg_data
"""
import argparse
import re
from pathlib import Path

import numpy as np
import tifffile

SLICE_RE = re.compile(r"^(.*)_z(\d+)\.ome\.tif$")


def read_imagej_scale(image_path: str | Path) -> tuple[float, float]:
    """Return (xy_pixel_um, z_spacing_um) parsed from ImageJ TIFF metadata."""
    with tifffile.TiffFile(image_path) as t:
        meta = t.imagej_metadata or {}
        z_spacing = float(meta.get("spacing", 1.0))
        xy_res_tag = t.pages[0].tags.get("XResolution")
        if xy_res_tag is not None:
            num, den = xy_res_tag.value
            xy_pixel_um = den / num  # pixels/µm → µm/pixel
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
        sample_name = m.group(1)
        samples.setdefault(sample_name, []).append(f)
    return samples


def load_label_volume(slice_files: list[Path]) -> np.ndarray:
    def z_index(f: Path) -> int:
        return int(SLICE_RE.match(f.name).group(2))

    slice_files = sorted(slice_files, key=z_index)
    slices = [tifffile.imread(str(f)) for f in slice_files]
    return np.stack(slices, axis=0).astype(np.uint8)


def load_raw_channel0(raw_path: Path) -> np.ndarray:
    raw = tifffile.imread(str(raw_path))
    if raw.ndim == 4:      # (Z, C, Y, X)
        return raw[:, 0]
    elif raw.ndim == 3:    # (Z, Y, X) — already single-channel
        return raw
    raise ValueError(f"Unexpected raw volume shape {raw.shape} for {raw_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Convert QuPath semantic exports to exmseg training data")
    parser.add_argument("--labels_dir", type=Path, required=True,
                        help="Directory of QuPath per-slice semantic label exports (<sample>_z###.ome.tif)")
    parser.add_argument("--raw_dir", type=Path, required=True,
                        help="Directory of raw volume TIFs (<sample>.tif), channel 0 = NHS")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Output directory for <slug>/image.tif + labels/{mito,nucleus}.tif")
    args = parser.parse_args()

    samples = find_samples(args.labels_dir)
    print(f"Found {len(samples)} sample(s) in {args.labels_dir}")

    for sample_name, slice_files in samples.items():
        raw_path = args.raw_dir / f"{sample_name}.tif"
        if not raw_path.exists():
            print(f"  SKIP '{sample_name}': no matching raw file at {raw_path}")
            continue

        semantic = load_label_volume(slice_files)
        image = load_raw_channel0(raw_path)

        if image.shape != semantic.shape:
            print(f"  SKIP '{sample_name}': shape mismatch image={image.shape} vs labels={semantic.shape}")
            continue

        slug = slugify(sample_name)
        out_dir = args.output_dir / slug
        labels_dir = out_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)

        # Preserve pixel calibration from the raw file so downstream (rendering,
        # in mito-exm-render) can read it back via read_imagej_scale() instead
        # of relying on a hardcoded, potentially-wrong constant.
        xy_pixel_um, z_spacing_um = read_imagej_scale(raw_path)
        tifffile.imwrite(
            str(out_dir / "image.tif"), image,
            imagej=True,
            resolution=(1 / xy_pixel_um, 1 / xy_pixel_um),
            metadata={"spacing": z_spacing_um, "unit": "um", "axes": "ZYX"},
        )
        tifffile.imwrite(str(labels_dir / "mito.tif"), (semantic == 1).astype(np.uint8))
        tifffile.imwrite(str(labels_dir / "nucleus.tif"), (semantic == 2).astype(np.uint8))

        n_mito = int((semantic == 1).sum())
        n_nuc  = int((semantic == 2).sum())
        n_bg   = int((semantic == 0).sum())
        print(f"  '{sample_name}' -> {out_dir}  shape={image.shape}  "
              f"mito={n_mito} nucleus={n_nuc} background={n_bg}")

    print("Done.")


if __name__ == "__main__":
    main()
