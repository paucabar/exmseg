from monai.losses import DiceCELoss


def build_loss_fn():
    """
    DiceCE loss: background excluded from Dice to avoid it dominating the metric
    (organelle voxels are typically <5% of the volume).
    Label tensor must be (B, 1, D, H, W) long when to_onehot_y=True.
    """
    return DiceCELoss(
        include_background=False,
        softmax=True,
        to_onehot_y=True,
        lambda_dice=0.5,
        lambda_ce=0.5,
    )
