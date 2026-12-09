"""Read exmseg YAML configuration files (see configs/mito_3d_border_8vol.yaml)."""
from pathlib import Path

import yaml

from exmseg.training.config import TrainingConfig


def load_config(path: str | Path) -> dict:
    """Load a YAML config into a dict with (possibly empty) top-level sections."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for section in ("convert", "prepare", "train", "model", "predict"):
        cfg.setdefault(section, {})
    return cfg


def training_config_from(cfg: dict, **overrides) -> TrainingConfig:
    """Build a TrainingConfig from the ``train`` and ``model`` sections.

    Keys missing from the file keep the TrainingConfig defaults. ``overrides``
    (non-None values only) take precedence over the file.
    """
    t = dict(cfg.get("train", {}))
    m = cfg.get("model", {})
    file_prepared_dir = t.pop("prepared_dir", "prepared_data")
    prepared_dir = Path(overrides.pop("prepared_dir", None) or file_prepared_dir)
    sched = t.pop("lr_scheduler", {}) or {}
    loss = t.pop("loss", {}) or {}

    kwargs = dict(t)
    kwargs["train_dir"] = (prepared_dir / "train_tiles").as_posix()
    kwargs["val_dir"] = (prepared_dir / "val_tiles").as_posix()
    for key, name in (("factor", "lr_scheduler_factor"), ("patience", "lr_scheduler_patience"),
                      ("min_lr", "lr_scheduler_min_lr")):
        if key in sched:
            kwargs[name] = sched[key]
    for key in ("lambda_dice", "lambda_ce"):
        if key in loss:
            kwargs[key] = loss[key]
    if "n_classes" in m:
        kwargs["n_classes"] = m["n_classes"]
    for key, name in (("channels", "model_channels"), ("strides", "model_strides"),
                      ("num_res_units", "model_num_res_units"), ("dropout", "model_dropout")):
        if key in m:
            kwargs[name] = m[key]
    kwargs.update({k: v for k, v in overrides.items() if v is not None})

    unknown = set(kwargs) - set(TrainingConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown training option(s) in config: {sorted(unknown)}")
    return TrainingConfig(**kwargs)
