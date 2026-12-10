"""The YAML configs must reproduce the recorded settings of the published models."""
import json
from pathlib import Path

import pytest

from exmseg.config_file import load_config, training_config_from
from exmseg.utils import model_building as mb

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mito_3d_border_8vol.yaml"
RECORD = ROOT / "reference" / "mito_3d_border_8vol" / "training_config.json"
PUBLISHED = ("mito_3d_border_8vol", "nucleus_3d_ds3_8vol")
NUCLEUS_CONFIG = ROOT / "configs" / "nucleus_3d_ds3_8vol.yaml"


@pytest.mark.parametrize("name", PUBLISHED)
def test_config_matches_recorded_training_config(name):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    tc = training_config_from(cfg, prepared_dir=f"prepared_data_{name}",
                              output_dir=f"runs/{name}", device="cuda")
    recorded = json.loads((ROOT / "reference" / name / "training_config.json").read_text())
    for key, value in recorded.items():
        assert getattr(tc, key) == value, key


def test_config_matches_code_defaults_for_fixed_recipe():
    cfg = load_config(CONFIG)
    tc = training_config_from(cfg)
    assert tc.model_kwargs() == {
        "channels": list(mb.DEFAULT_CHANNELS),
        "strides": [list(s) for s in mb.DEFAULT_STRIDES],
        "num_res_units": mb.DEFAULT_NUM_RES_UNITS,
        "dropout": mb.DEFAULT_DROPOUT,
    }
    assert (tc.lr_scheduler_factor, tc.lr_scheduler_patience, tc.lr_scheduler_min_lr) == (0.5, 50, 1e-6)
    assert (tc.lambda_dice, tc.lambda_ce) == (0.5, 0.5)
    p = cfg["prepare"]
    assert (p["n_patches_per_volume"], p["patch_size"], p["val_fraction"], p["seed"], p["pos_fraction"]) == \
        (400, [16, 512, 512], 0.2, 42, 0.5)
    assert cfg["predict"]["patch_size"] == [16, 512, 512] and cfg["predict"]["overlap"] == 0.25


@pytest.mark.parametrize("name", PUBLISHED)
def test_released_config_has_no_withheld_samples(name):
    samples = load_config(ROOT / "configs" / f"{name}.yaml")["prepare"]["samples"]
    assert len(samples) == 5 and not any(s.startswith("bn_") for s in samples)


def test_nucleus_config_ds3_recipe():
    """Nucleus model: ds3 data, 16x256x256 tiles, and the same downsample and window at predict time."""
    cfg = load_config(NUCLEUS_CONFIG)
    tc = training_config_from(cfg)
    assert tc.model_kwargs()["channels"] == list(mb.DEFAULT_CHANNELS)
    assert tc.model_kwargs()["strides"] == [list(s) for s in mb.DEFAULT_STRIDES]
    assert cfg["convert"]["downsample"] == 3.0 and cfg["convert"]["border_value"] is None
    assert cfg["prepare"]["patch_size"] == [16, 256, 256]
    assert cfg["predict"]["xy_downsample"] == 3.0
    assert cfg["predict"]["patch_size"] == cfg["prepare"]["patch_size"]
    assert cfg["model"]["n_classes"] == 2
