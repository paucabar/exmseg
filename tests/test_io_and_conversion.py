import numpy as np
import tifffile

from exmseg.conversion import convert_qupath_export, slugify
from exmseg.io import load_channel, read_imagej_scale, write_imagej_volume


def test_imagej_volume_roundtrip(tmp_path):
    vol = np.arange(4 * 8 * 8, dtype=np.uint8).reshape(4, 8, 8)
    write_imagej_volume(tmp_path / "v.tif", vol, xy_pixel_um=0.0497, z_spacing_um=0.2595)
    xy, z = read_imagej_scale(tmp_path / "v.tif")
    assert abs(xy - 0.0497) < 1e-6 and abs(z - 0.2595) < 1e-9
    with tifffile.TiffFile(tmp_path / "v.tif") as t:
        assert t.series[0].axes == "ZYX"
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "v.tif"), vol)


def test_read_scale_centimetre_unit(tmp_path):
    # 0.15 µm/px stored as pixels per centimetre (as in QuPath OME-TIFF exports)
    tifffile.imwrite(tmp_path / "cm.tif", np.zeros((8, 8), np.uint8),
                     resolution=(1e4 / 0.15, 1e4 / 0.15), resolutionunit="CENTIMETER")
    xy, _ = read_imagej_scale(tmp_path / "cm.tif")
    assert abs(xy - 0.15) < 1e-6


def test_load_channel(tmp_path):
    zcyx = np.random.default_rng(0).integers(0, 100, (3, 2, 5, 5), dtype=np.uint16)
    tifffile.imwrite(tmp_path / "zcyx.tif", zcyx, imagej=True, metadata={"axes": "ZCYX"})
    np.testing.assert_array_equal(load_channel(tmp_path / "zcyx.tif", 0), zcyx[:, 0])
    np.testing.assert_array_equal(load_channel(tmp_path / "zcyx.tif", 1), zcyx[:, 1])


def test_convert_qupath_export(tmp_path):
    rng = np.random.default_rng(0)
    labels_dir, images_dir, raw_dir = (tmp_path / d for d in ("labels", "images", "raw"))
    for d in (labels_dir, images_dir, raw_dir):
        d.mkdir()
    name = "Sample A_1"
    for z in range(3):
        tifffile.imwrite(labels_dir / f"{name}_z{z:03d}.ome.tif", rng.integers(0, 3, (16, 16), dtype=np.uint8))
        tifffile.imwrite(images_dir / f"{name}_z{z:03d}.ome.tif", rng.integers(0, 999, (2, 16, 16), dtype=np.uint16))
    write_imagej_volume(raw_dir / f"{name}.tif", np.zeros((3, 16, 16), np.uint16), 0.05, 0.25)

    convert_qupath_export(labels_dir, images_dir, raw_dir, downsample=1.0,
                          output_dir=tmp_path / "out", border_value=2)
    out = tmp_path / "out" / slugify(name)
    assert slugify(name) == "sample_a_1"
    image = tifffile.imread(out / "image.tif")
    assert image.shape == (3, 16, 16)
    lab = np.stack([tifffile.imread(labels_dir / f"{name}_z{z:03d}.ome.tif") for z in range(3)])
    np.testing.assert_array_equal(tifffile.imread(out / "labels" / "01_interior.tif"), lab == 1)
    np.testing.assert_array_equal(tifffile.imread(out / "labels" / "02_border.tif"), lab == 2)
    assert abs(read_imagej_scale(out / "image.tif")[0] - 0.05) < 1e-6
