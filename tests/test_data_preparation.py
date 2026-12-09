import json

import numpy as np
import tifffile

from exmseg.data_preparation.data_preparation import (
    extract_patches, load_semantic_label, normalise_volume, prepare_dataset)


def _make_sample(d, shape, seed):
    rng = np.random.default_rng(seed)
    (d / "labels").mkdir(parents=True)
    tifffile.imwrite(d / "image.tif", rng.integers(0, 4000, shape, dtype=np.uint16))
    lab = rng.random(shape)
    tifffile.imwrite(d / "labels" / "01_interior.tif", (lab > 0.9).astype(np.uint8), photometric="minisblack")
    tifffile.imwrite(d / "labels" / "02_border.tif", ((lab > 0.85) & (lab <= 0.9)).astype(np.uint8), photometric="minisblack")


def test_normalise_volume_range_and_percentiles():
    x = np.arange(1000, dtype=np.uint16).reshape(10, 10, 10)
    y = normalise_volume(x)
    assert y.min() == 0.0 and y.max() == 1.0
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    np.testing.assert_allclose(y[5, 5, 5], (555 - lo) / (hi - lo))
    assert normalise_volume(np.ones((2, 2, 2))).sum() == 0


def test_label_classes_follow_alphabetical_file_order(tmp_path):
    _make_sample(tmp_path / "s", (4, 8, 8), 0)
    semantic, names = load_semantic_label(tmp_path / "s" / "labels")
    assert names == ["01_interior", "02_border"]
    assert set(np.unique(semantic)) <= {0, 1, 2}


def test_extract_patches_reproducible_and_balanced():
    rng0 = np.random.default_rng(1)
    image = rng0.random((10, 40, 40))
    semantic = np.zeros((10, 40, 40), np.uint8)
    semantic[4:6, 10:12, 10:12] = 1
    a = extract_patches(image, semantic, 10, 4, 16, 16, rng=np.random.default_rng(42))
    b = extract_patches(image, semantic, 10, 4, 16, 16, rng=np.random.default_rng(42))
    assert all(np.array_equal(p["image"], q["image"]) for p, q in zip(a, b))
    assert all(p["image"].shape == (4, 16, 16) for p in a)
    # first half of the tiles is centred on foreground -> contains foreground
    assert all(p["label"].any() for p in a[:5])


def test_prepare_dataset_split(tmp_path):
    for i in range(2):
        _make_sample(tmp_path / "data" / f"s{i}", (12, 48, 48), i)
    cfg = prepare_dataset([tmp_path / "data" / "s0", tmp_path / "data" / "s1"], tmp_path / "prep",
                          n_patches_per_volume=10, patch_depth=4, patch_height=16, patch_width=16,
                          val_fraction=0.2, seed=42)
    assert (cfg["n_train"], cfg["n_val"], cfg["n_classes"]) == (16, 4, 3)
    assert len(list((tmp_path / "prep" / "train_tiles").glob("*.npy"))) == 16
    assert json.loads((tmp_path / "prep" / "data_config.json").read_text())["pos_fraction"] == 0.5
    assert not (tmp_path / "prep" / "_tmp_patches").exists()
