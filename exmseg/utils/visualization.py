import os

import matplotlib.pyplot as plt
import numpy as np


def _build_palette(n_classes, alpha=0.6):
    palette = np.zeros((n_classes, 4), dtype=np.float32)
    tab_colours = plt.cm.tab10.colors
    for c in range(1, n_classes):
        r, g, b = tab_colours[(c - 1) % len(tab_colours)]
        palette[c] = [r, g, b, alpha]
    return palette


def show_slices(image, gt_label, pred_logits, n_slices=4, output_dir="."):
    """Save a Z-slice grid (image | GT | prediction) for one 3D sample."""
    img = image.cpu().squeeze(0).numpy()                        # (D,H,W)
    gt = gt_label.cpu().numpy().astype(np.int32)                # (D,H,W)
    pred = pred_logits.cpu().float().argmax(0).numpy().astype(np.int32)  # (D,H,W)

    n_classes = int(pred_logits.shape[0])
    palette = _build_palette(n_classes)

    D = img.shape[0]
    slice_idx = np.linspace(0, D - 1, min(n_slices, D), dtype=int)

    fig, axes = plt.subplots(len(slice_idx), 3, figsize=(9, 3 * len(slice_idx)))
    if len(slice_idx) == 1:
        axes = axes[np.newaxis]

    for col, title in enumerate(["Image", "GT Label", "Prediction"]):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")

    for row, z in enumerate(slice_idx):
        axes[row, 0].imshow(img[z], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_ylabel(f"Z={z}", fontsize=8)
        axes[row, 1].imshow(img[z], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].imshow(palette[gt[z]])
        axes[row, 2].imshow(img[z], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(palette[pred[z]])
        for col in range(3):
            axes[row, col].axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "prediction_example_plot.pdf"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)


def loss_plot_fn(train_loss, val_loss, output_dir="."):
    fig, ax = plt.subplots()
    ax.plot(range(1, len(train_loss) + 1), train_loss, label="Train loss")
    ax.plot(range(1, len(val_loss) + 1), val_loss, label="Val loss")
    ax.set_title("Loss vs epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_plot.pdf"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def loss_plot_log_fn(train_loss, val_loss, output_dir="."):
    fig, ax = plt.subplots()
    ax.plot(range(1, len(train_loss) + 1), train_loss, label="Train loss")
    ax.plot(range(1, len(val_loss) + 1), val_loss, label="Val loss")
    ax.set_yscale("log")
    ax.set_title("Loss vs epoch (log)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_plot_log.pdf"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_dice_scores_fn(dice_history, class_names, mean_dice_history, output_dir="."):
    epochs = np.arange(1, len(mean_dice_history) + 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, name in enumerate(class_names):
        scores = [d[i] if i < len(d) else float("nan") for d in dice_history]
        ax.plot(epochs, scores, label=f"Dice {name}")
    ax.plot(epochs, mean_dice_history, label="Mean Dice", linewidth=2, linestyle="--")
    best_epoch = int(np.argmax(mean_dice_history)) + 1
    ax.axvline(best_epoch, color="red", linestyle="--", label=f"Best epoch {best_epoch}")
    ax.set_title("Dice per epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "dice_scores_plot.pdf"), bbox_inches="tight", dpi=150)
    plt.close(fig)
