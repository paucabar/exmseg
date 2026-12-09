from dataclasses import dataclass, field

import torch

from exmseg.utils.model_building import (
    DEFAULT_CHANNELS,
    DEFAULT_DROPOUT,
    DEFAULT_NUM_RES_UNITS,
    DEFAULT_STRIDES,
)


@dataclass
class TrainingConfig:
    """Configuration for exmseg model training.

    Defaults are the package defaults; the values used for the published model
    are in ``configs/mito_3d_border_8vol.yaml``. Fixed (not configurable) parts
    of the recipe: Adam optimizer, DiceCE loss with include_background=False and
    softmax, bfloat16 autocast with GradScaler, finite-loss guard, and the
    augmentations in ``exmseg/transforms/transforms.py``.
    """
    learning_rate: float = 1e-3     # Adam
    batch_size: int = 2
    num_epochs: int = 500
    # num_workers=0 is safe on all platforms. With cache_dataset=True each worker
    # process holds a copy of the cache (on Windows workers are spawned), so increase with caution.
    num_workers: int = 0
    n_classes: int = 3              # background + n foreground classes (auto-detected from data_config.json)
    pin_memory: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    train_dir: str = "prepared_data/train_tiles"
    val_dir: str = "prepared_data/val_tiles"
    load_checkpoint: bool = False   # resume from <output_dir>/model_checkpoint.pth.tar
    model_name: str = "exmseg"
    output_dir: str = "."
    seed: int = None
    use_lr_scheduler: bool = True   # ReduceLROnPlateau on val_loss
    early_stopping_patience: int = 0        # 0 = disabled; criterion: mean foreground Dice
    early_stopping_min_delta: float = 0.001
    grad_clip_max_norm: float = 1.0  # clip gradient norm after scaler.unscale_(); guards against AMP divergence
    class_weight: list = None  # [background, class1, class2, ...] for DiceCELoss; None = unweighted
    cache_dataset: bool = True  # eager-load every patch into RAM (fast, but O(n_patches * patch_size) RAM --
    # disable for large patch counts/sizes that don't fit, at the cost of re-reading each patch from disk every epoch
    # ReduceLROnPlateau(optimizer, factor, patience, min_lr), stepped on validation loss
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 50
    lr_scheduler_min_lr: float = 1e-6
    # DiceCE term weights
    lambda_dice: float = 0.5
    lambda_ce: float = 0.5
    # UNet architecture (see exmseg.utils.model_building.model_fn)
    model_channels: list = field(default_factory=lambda: list(DEFAULT_CHANNELS))
    model_strides: list = field(default_factory=lambda: [list(s) for s in DEFAULT_STRIDES])
    model_num_res_units: int = DEFAULT_NUM_RES_UNITS
    model_dropout: float = DEFAULT_DROPOUT

    def model_kwargs(self) -> dict:
        """Architecture keyword arguments for ``model_fn`` (also stored in checkpoints)."""
        return {
            "channels": list(self.model_channels),
            "strides": [list(s) for s in self.model_strides],
            "num_res_units": self.model_num_res_units,
            "dropout": self.model_dropout,
        }
