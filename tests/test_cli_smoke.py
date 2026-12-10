"""End-to-end CLI smoke test on tiny synthetic data (CPU, a few seconds)."""
import textwrap

import numpy as np
import pytest
import tifffile

from exmseg.cli import main
from exmseg.io import write_imagej_volume


def test_prepare_train_predict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        d = tmp_path / "data" / name
        (d / "labels").mkdir(parents=True)
        write_imagej_volume(d / "image.tif", rng.integers(0, 4000, (8, 64, 64), dtype=np.uint16), 0.05, 0.25)
        lab = rng.random((8, 64, 64))
        tifffile.imwrite(d / "labels" / "01_interior.tif", (lab > 0.8).astype(np.uint8))
        tifffile.imwrite(d / "labels" / "02_border.tif", ((lab > 0.7) & (lab <= 0.8)).astype(np.uint8))
    (tmp_path / "cfg.yaml").write_text(textwrap.dedent("""
        prepare:
          data_root: data
          samples: [a, b]
          output_dir: prep
          n_patches_per_volume: 4
          patch_size: [4, 32, 32]
          val_fraction: 0.25
          seed: 42
        train:
          prepared_dir: prep
          output_dir: run
          batch_size: 2
          num_epochs: 1
          num_workers: 0
          pin_memory: false
          seed: 42
          class_weight: [0.1, 0.6, 0.3]
        model:
          n_classes: 3
          channels: [8, 16, 32, 64]
        predict:
          patch_size: [4, 32, 32]
    """))
    main(["prepare", "--config", "cfg.yaml"])
    main(["train", "--config", "cfg.yaml", "--device", "cpu"])
    assert (tmp_path / "run" / "best_weights_model.pth").exists() or \
        (tmp_path / "run" / "last_epoch_model.pth").exists()
    weights = tmp_path / "run" / "last_epoch_model.pth"
    main(["predict", "--config", "cfg.yaml", "--weights", str(weights), "--device", "cpu",
          "--input", "data/a/image.tif", "--output", "pred.tif", "--save_probabilities"])
    pred = tifffile.imread(tmp_path / "pred.tif")
    assert pred.shape == (8, 64, 64) and pred.dtype == np.uint8
    assert np.load(tmp_path / "pred_probs.npy").shape == (3, 8, 64, 64)
    # existing outputs are never overwritten
    with pytest.raises(SystemExit):
        main(["predict", "--weights", str(weights), "--device", "cpu",
              "--input", "data/a/image.tif", "--output", "pred.tif"])
    with pytest.raises(SystemExit):
        main(["prepare", "--config", "cfg.yaml"])


def test_predict_takes_nucleus_options_from_config(tmp_path, monkeypatch):
    """`predict --config configs/nucleus_3d_ds3_8vol.yaml` must run at ds3 with 16x256x256 windows."""
    from pathlib import Path

    import exmseg.inference as inference
    from exmseg.utils.model_building import model_fn

    config = Path(__file__).resolve().parents[1] / "configs" / "nucleus_3d_ds3_8vol.yaml"
    seen = {}

    def fake_predict(model, image, device, **kwargs):
        seen.update(kwargs)
        return np.zeros((2,) + image.shape, dtype=np.float32)

    monkeypatch.setattr(inference, "load_model", lambda w, d: (model_fn("cpu", n_classes=2), 2))
    monkeypatch.setattr(inference, "predict_probabilities", fake_predict)
    write_imagej_volume(tmp_path / "img.tif", np.zeros((4, 30, 33), dtype=np.uint16), 0.05, 0.25)
    main(["predict", "--config", str(config), "--weights", "unused.pth", "--device", "cpu",
          "--input", str(tmp_path / "img.tif"), "--output", str(tmp_path / "pred.tif")])
    assert seen["xy_downsample"] == 3.0 and list(seen["patch_size"]) == [16, 256, 256]
    assert tifffile.imread(tmp_path / "pred.tif").shape == (4, 30, 33)
