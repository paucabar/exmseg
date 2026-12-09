"""TIFF input/output helpers shared by conversion and inference."""
from pathlib import Path

import numpy as np
import tifffile

# TIFF ResolutionUnit tag values -> micrometres per unit.
# 1 (NONE) is what ImageJ writes for hyperstacks calibrated in µm: the
# resolution is then already "pixels per µm".
_UM_PER_RESOLUTION_UNIT = {1: 1.0, 2: 25400.0, 3: 10000.0}


def read_imagej_scale(image_path: str | Path) -> tuple[float, float]:
    """Return ``(xy_pixel_um, z_spacing_um)`` from TIFF/ImageJ metadata.

    XY pixel size comes from the XResolution tag; Z spacing from the ImageJ
    ``spacing`` entry. Missing values fall back to 1.0.

    ImageJ hyperstacks calibrated in µm store ResolutionUnit=1 (none) with the
    resolution in pixels/µm. Files that store ResolutionUnit=2 (inch) or 3
    (centimetre), e.g. QuPath OME-TIFF exports, are converted to µm.
    """
    with tifffile.TiffFile(image_path) as t:
        meta = t.imagej_metadata or {}
        z_spacing = float(meta.get("spacing", 1.0))
        page = t.pages[0]
        xy_res_tag = page.tags.get("XResolution")
        if xy_res_tag is not None:
            num, den = xy_res_tag.value
            unit_tag = page.tags.get("ResolutionUnit")
            unit = int(unit_tag.value) if unit_tag is not None else 1
            # den/num = size of one pixel in the file's resolution unit
            xy_pixel_um = den / num * _UM_PER_RESOLUTION_UNIT.get(unit, 1.0)
        else:
            xy_pixel_um = 1.0
    return xy_pixel_um, z_spacing


def load_channel(path: str | Path, channel: int = 0) -> np.ndarray:
    """Load a 3D volume as ``(Z, Y, X)``.

    A 4D TIFF is interpreted as ``(Z, C, Y, X)`` (ImageJ hyperstack order) and
    ``channel`` is selected; a 3D TIFF is returned unchanged.
    """
    path = Path(path)
    raw = tifffile.imread(str(path))
    if raw.ndim == 4:      # (Z, C, Y, X)
        return raw[:, channel]
    if raw.ndim == 3:      # (Z, Y, X), already single-channel
        return raw
    raise ValueError(f"Unexpected volume shape {raw.shape} for {path.name}; expected ZYX or ZCYX")


def write_imagej_volume(path: str | Path, volume: np.ndarray, xy_pixel_um: float, z_spacing_um: float):
    """Write a ``(Z, Y, X)`` volume as an ImageJ hyperstack TIFF with µm calibration.

    ``axes="ZYX"`` is set explicitly: without it tifffile labels the leading
    dimension as channels, and ``IJ.openImage`` then reports a single slice.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(path), volume,
        imagej=True,
        resolution=(1 / xy_pixel_um, 1 / xy_pixel_um),
        metadata={"spacing": z_spacing_um, "unit": "um", "axes": "ZYX"},
    )
