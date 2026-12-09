import csv
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from exmseg.training.config import TrainingConfig
from exmseg.training.train_loop import train_loop
from exmseg.utils import (
    build_loss_fn,
    evaluate,
    get_datasets,
    get_loaders,
    load_checkpoint,
    loss_plot_fn,
    loss_plot_log_fn,
    model_fn,
    plot_dice_scores_fn,
    save_checkpoint,
)
from exmseg.transforms.transforms import get_train_transforms, get_val_transforms


def train(config: TrainingConfig, class_names=None):
    """Train a model from prepared tiles and write all outputs to ``config.output_dir``.

    Outputs: training_config.json, training_log.csv (one row per epoch),
    best_weights_model.pth (best mean foreground validation Dice),
    last_epoch_model.pth, model_checkpoint.pth.tar (for resuming) and PDF plots.

    Note: training is not bit-reproducible even with a seed (MONAI random
    transforms, DataLoader workers and non-deterministic cuDNN kernels).
    """
    os.makedirs(config.output_dir, exist_ok=True)

    if config.seed is not None:
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        np.random.seed(config.seed)
        random.seed(config.seed)

    # Auto-load class names and validate n_classes from data_config.json
    if class_names is None:
        data_config_path = Path(config.train_dir).parent / "data_config.json"
        if data_config_path.exists():
            with open(data_config_path) as f:
                data_cfg = json.load(f)
            class_names = data_cfg["class_names"]
            if config.n_classes != data_cfg["n_classes"]:
                raise ValueError(
                    f"Config n_classes={config.n_classes} does not match "
                    f"data_config n_classes={data_cfg['n_classes']}"
                )
        else:
            class_names = [f"class_{i}" for i in range(1, config.n_classes)]

    device = config.device

    with open(os.path.join(config.output_dir, "training_config.json"), "w") as f:
        json.dump(asdict(config), f, indent=2)

    train_tf = get_train_transforms()
    val_tf = get_val_transforms()
    train_ds, val_ds = get_datasets(
        config.train_dir, config.val_dir, train_tf, val_tf, cache=config.cache_dataset
    )
    if config.cache_dataset:
        train_ds.populate_cache()
        val_ds.populate_cache()

    model_kwargs = config.model_kwargs()
    model = model_fn(device, n_classes=config.n_classes, **model_kwargs)
    loss_fn = build_loss_fn(
        config.class_weight, lambda_dice=config.lambda_dice, lambda_ce=config.lambda_ce
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler(device)

    scheduler = None
    if config.use_lr_scheduler:
        scheduler = ReduceLROnPlateau(
            optimizer,
            factor=config.lr_scheduler_factor,
            patience=config.lr_scheduler_patience,
            min_lr=config.lr_scheduler_min_lr,
        )

    train_loss, val_loss = [], []
    dice_history, mean_dice_history = [], []
    best_score = 0.0
    last_epoch = 0
    _es_best = 0.0
    _es_counter = 0

    csv_path = os.path.join(config.output_dir, "training_log.csv")
    _csv_header_written = os.path.exists(csv_path) and config.load_checkpoint

    checkpoint_path = os.path.join(config.output_dir, "model_checkpoint.pth.tar")
    best_weights_path = os.path.join(config.output_dir, "best_weights_model.pth")
    last_weights_path = os.path.join(config.output_dir, "last_epoch_model.pth")

    if config.load_checkpoint:
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        last_epoch, train_loss, val_loss, dice_history, mean_dice_history, best_score = \
            load_checkpoint(checkpoint, model, optimizer)
        if scheduler is not None and "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])

    train_loader, val_loader = get_loaders(
        train_ds, val_ds, config.batch_size, config.num_workers, config.pin_memory
    )

    show_epochs = sorted(set(
        min(max(int(config.num_epochs * f) - 1, 0), config.num_epochs - 1)
        for f in [0.25, 0.5, 0.75, 1.0]
    ))

    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")

        t_loss = train_loop(
            train_loader, model, optimizer, loss_fn, scaler, device,
            max_grad_norm=config.grad_clip_max_norm,
        )
        train_loss.append(t_loss)

        show = epoch in show_epochs
        v_loss, dice_list, mean_dice = evaluate(
            val_loader, model, loss_fn, device, config.n_classes,
            show_results=show, output_dir=config.output_dir,
        )
        val_loss.append(v_loss)
        dice_history.append(dice_list)
        mean_dice_history.append(mean_dice)

        if scheduler is not None:
            scheduler.step(v_loss)

        dice_str = " | ".join(
            f"Dice {name}: {dice_list[i]:.4f}"
            for i, name in enumerate(class_names)
            if i < len(dice_list)
        )
        print(f"Train: {t_loss:.4f} | Val: {v_loss:.4f} | {dice_str} | mDice: {mean_dice:.4f}")

        if mean_dice > best_score:
            best_score = mean_dice
            torch.save(
                {"state_dict": model.state_dict(), "n_classes": config.n_classes,
                 "model_kwargs": model_kwargs},
                best_weights_path,
            )

        # CSV logging
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not _csv_header_written:
                dice_cols = [f"dice_{name}" for name in class_names]
                writer.writerow(["epoch", "train_loss", "val_loss"] + dice_cols + ["mean_dice"])
                _csv_header_written = True
            dice_vals = [
                dice_list[i] if i < len(dice_list) else float("nan")
                for i in range(len(class_names))
            ]
            writer.writerow([epoch + 1 + last_epoch, t_loss, v_loss] + dice_vals + [mean_dice])

        # Early stopping on mean foreground Dice
        if config.early_stopping_patience > 0:
            if mean_dice >= _es_best + config.early_stopping_min_delta:
                _es_best = mean_dice
                _es_counter = 0
            else:
                _es_counter += 1
            if _es_counter >= config.early_stopping_patience:
                print(
                    f"Early stopping at epoch {epoch + 1 + last_epoch}: "
                    f"no improvement > {config.early_stopping_min_delta} for "
                    f"{config.early_stopping_patience} consecutive epochs."
                )
                break

        save_checkpoint(
            {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epoch + 1 + last_epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "dice_history": dice_history,
                "mean_dice_history": mean_dice_history,
                "best_score": best_score,
                "n_classes": config.n_classes,
            },
            filename=checkpoint_path,
        )

    torch.save(
        {"state_dict": model.state_dict(), "n_classes": config.n_classes,
         "model_kwargs": model_kwargs},
        last_weights_path,
    )
    loss_plot_fn(train_loss, val_loss, output_dir=config.output_dir)
    loss_plot_log_fn(train_loss, val_loss, output_dir=config.output_dir)
    plot_dice_scores_fn(dice_history, class_names, mean_dice_history, output_dir=config.output_dir)
