"""
Train an exmseg semantic 3D segmentation model.

Usage:
  python scripts/train_model.py \\
      --train_dir prepared_data/train_tiles \\
      --val_dir prepared_data/val_tiles \\
      --output_dir runs/exm_run1 \\
      --num_epochs 500 --batch_size 2 --seed 42
"""

import argparse
import json
from pathlib import Path

import torch

from exmseg.training.config import TrainingConfig
from exmseg.training.train import train


def main():
    parser = argparse.ArgumentParser(description="Train exmseg model")

    parser.add_argument("--learning_rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--batch_size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument("--num_epochs", type=int, default=TrainingConfig.num_epochs)
    parser.add_argument("--num_workers", type=int, default=TrainingConfig.num_workers)
    parser.add_argument(
        "--n_classes", type=int, default=None,
        help="Number of classes including background. Auto-detected from data_config.json if omitted.",
    )
    parser.add_argument("--train_dir", type=str, default=TrainingConfig.train_dir)
    parser.add_argument("--val_dir", type=str, default=TrainingConfig.val_dir)
    parser.add_argument("--load_checkpoint", action="store_true",
                        help="Resume from <output_dir>/model_checkpoint.pth.tar")
    parser.add_argument("--model_name", type=str, default=TrainingConfig.model_name)
    parser.add_argument("--output_dir", type=str, default=TrainingConfig.output_dir)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no_lr_scheduler", action="store_true",
                        help="Disable ReduceLROnPlateau learning rate scheduler")
    parser.add_argument("--early_stopping_patience", type=int,
                        default=TrainingConfig.early_stopping_patience)
    parser.add_argument("--early_stopping_min_delta", type=float,
                        default=TrainingConfig.early_stopping_min_delta)
    parser.add_argument("--grad_clip_max_norm", type=float,
                        default=TrainingConfig.grad_clip_max_norm)
    parser.add_argument("--class_weight", type=float, nargs="+", default=None,
                        help="Per-class weight [background, class1, class2, ...] for DiceCELoss")
    parser.add_argument("--no_cache", action="store_true",
                        help="Disable eager in-RAM patch caching -- re-reads each patch from disk every "
                             "epoch instead. Use when n_patches * patch_size doesn't fit in system RAM "
                             "(cache=True copies the whole cache into each DataLoader worker process, so "
                             "this also removes that multiplication if num_workers > 0).")

    args = parser.parse_args()

    # Auto-detect n_classes from data_config.json if not specified on CLI
    n_classes = args.n_classes
    if n_classes is None:
        data_config_path = Path(args.train_dir).parent / "data_config.json"
        if data_config_path.exists():
            with open(data_config_path) as f:
                n_classes = json.load(f)["n_classes"]
            print(f"Auto-detected n_classes={n_classes} from {data_config_path}")
        else:
            n_classes = TrainingConfig.n_classes
            print(f"data_config.json not found; using default n_classes={n_classes}")

    config = TrainingConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        num_workers=args.num_workers,
        n_classes=n_classes,
        pin_memory=True,
        device="cuda" if torch.cuda.is_available() else "cpu",
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        load_checkpoint=args.load_checkpoint,
        model_name=args.model_name,
        output_dir=args.output_dir,
        seed=args.seed,
        use_lr_scheduler=not args.no_lr_scheduler,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        grad_clip_max_norm=args.grad_clip_max_norm,
        class_weight=args.class_weight,
        cache_dataset=not args.no_cache,
    )

    train(config)


if __name__ == "__main__":
    main()
