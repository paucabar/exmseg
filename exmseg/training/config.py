from dataclasses import dataclass

import torch


@dataclass
class TrainingConfig:
    """Configuration for exmseg model training."""
    learning_rate: float = 1e-3
    batch_size: int = 2
    num_epochs: int = 500
    # num_workers=0 is safe on all platforms.
    # On Windows each worker spawns a full process and copies the cache; increase with caution.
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
    use_lr_scheduler: bool = True   # ReduceLROnPlateau on val_loss (factor=0.5, patience=50)
    early_stopping_patience: int = 0        # 0 = disabled; criterion: mean foreground Dice
    early_stopping_min_delta: float = 0.001
    grad_clip_max_norm: float = 1.0  # clip gradient norm after scaler.unscale_(); guards against AMP divergence
    class_weight: list = None  # [background, class1, class2, ...] for DiceCELoss; None = unweighted
    cache_dataset: bool = True  # eager-load every patch into RAM (fast, but O(n_patches * patch_size) RAM --
    # disable for large patch counts/sizes that don't fit, at the cost of re-reading each patch from disk every epoch
