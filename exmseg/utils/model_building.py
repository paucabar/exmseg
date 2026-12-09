import random

import numpy as np
import torch
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from torch.utils.data import DataLoader

from exmseg.dataset.exmseg_dataset import ExmSegDataset


def model_fn(device, n_classes=3):
    """
    Anisotropic 3D UNet: first two strides are XY-only (1,2,2) to respect the
    ~5x Z/XY voxel size ratio; third stride downsamples all dimensions (2,2,2).
    Instance norm is used throughout — batch sizes in 3D training are too small
    for batch norm statistics to be meaningful.
    """
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=n_classes,
        channels=(16, 32, 64, 128),
        strides=((1, 2, 2), (1, 2, 2), (2, 2, 2)),
        num_res_units=2,
        dropout=0.1,
        norm=Norm.INSTANCE,
    ).to(device)
    return model


def get_datasets(train_tile_dir, val_tile_dir, train_transform, val_transform, cache=True):
    train_ds = ExmSegDataset(tile_dir=train_tile_dir, transform=train_transform, cache=cache)
    val_ds = ExmSegDataset(tile_dir=val_tile_dir, transform=val_transform, cache=cache)
    return train_ds, val_ds


def worker_init_fn(worker_id):
    base_seed = torch.initial_seed() % 2**32
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)


def get_loaders(train_ds, val_ds, batch_size, num_workers=0, pin_memory=True):
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    return train_loader, val_loader
