import os

import numpy as np
import torch
import torch.nn.functional as F
from monai.metrics import DiceMetric

from exmseg.utils.visualization import show_slices


def evaluate(loader, model, loss_fn, device, n_classes, show_results=False, output_dir="."):
    """
    Evaluate on loader; returns (mean_val_loss, dice_per_class_list, mean_dice).

    dice_per_class_list has length (n_classes - 1): one entry per foreground class.
    """
    device_type = device.split(":")[0]
    model.eval()
    val_losses = []
    dice_metric = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=False)
    last_batch = None

    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)    # (B,1,D,H,W)
            y = batch["label"].to(device)    # (B,D,H,W)

            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
                pred = model(x)              # (B,C,D,H,W)

            val_losses.append(loss_fn(pred.float(), y.unsqueeze(1).long()).item())

            pred_hard = pred.float().argmax(dim=1)   # (B,D,H,W)
            pred_oh = F.one_hot(pred_hard, num_classes=n_classes).permute(0, 4, 1, 2, 3).float()
            y_oh = F.one_hot(y.long(), num_classes=n_classes).permute(0, 4, 1, 2, 3).float()
            dice_metric(y_pred=pred_oh, y=y_oh)

            last_batch = (x, y, pred)

    dice_per_class = dice_metric.aggregate()    # (n_classes-1,)
    dice_metric.reset()

    dice_list = dice_per_class.tolist()
    mean_dice = float(np.mean(dice_list)) if dice_list else 0.0

    if show_results and last_batch is not None:
        x, y, pred = last_batch
        show_slices(x[0], y[0], pred[0], output_dir=output_dir)

    model.train()
    return np.mean(val_losses), dice_list, mean_dice
