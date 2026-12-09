"""The YAML config must reproduce the recorded settings of the published model."""
import json
from pathlib import Path

from exmseg.config_file import load_config, training_config_from
from exmseg.utils import model_building as mb

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mito_3d_border_8vol.yaml"
RECORD = ROOT / "reference" / "mito_3d_border_8vol" / "training_config.json"


def test_config_matches_recorded_training_config():
    cfg = load_config(CONFIG)
    tc = training_config_from(cfg, prepared_dir="prepared_data_mito_3d_border_8vol",
                              output_dir="runs/mito_3d_border_8vol", device="cuda")
    recorded = json.loads(RECORD.read_text())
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


def test_released_config_has_no_withheld_samples():
    samples = load_config(CONFIG)["prepare"]["samples"]
    assert len(samples) == 5 and not any(s.startswith("bn_") for s in samples)
