import torch
from monai.losses import DiceCELoss


def build_loss_fn(class_weight=None):
    """
    DiceCE loss: background excluded from Dice to avoid it dominating the metric
    (organelle voxels are typically <5% of the volume).
    Label tensor must be (B, 1, D, H, W) long when to_onehot_y=True.

    class_weight, if given, must cover ALL classes including background
    (e.g. [background, mito, nucleus]) — DiceCELoss internally slices off
    index 0 for the Dice term (matching include_background=False) but passes
    the full vector to CrossEntropyLoss for the CE term.
    """
    weight = torch.tensor(class_weight, dtype=torch.float32) if class_weight is not None else None
    return DiceCELoss(
        include_background=False,
        softmax=True,
        to_onehot_y=True,
        lambda_dice=0.5,
        lambda_ce=0.5,
        weight=weight,
    )
