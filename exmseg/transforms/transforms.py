from monai.transforms import (
    Compose,
    RandAdjustContrastd,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandRotate90d,
    ToTensord,
)


def get_train_transforms():
    return Compose([
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        # Rotate 90° in XY only — Z is ~5× coarser than XY, so Z rotation is not meaningful
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3, spatial_axes=(1, 2)),
        RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.05),
        RandGaussianSmoothd(
            keys=["image"], prob=0.2,
            sigma_x=(0.5, 1.5), sigma_y=(0.5, 1.5), sigma_z=(0.0, 0.5),
        ),
        RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.5)),
        ToTensord(keys=["image", "label"]),
    ])


def get_val_transforms():
    return Compose([ToTensord(keys=["image", "label"])])
