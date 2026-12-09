import random

import numpy as np
import torch
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from torch.utils.data import DataLoader

from exmseg.dataset.exmseg_dataset import ExmSegDataset


# Architecture of the published model. Training stores the values actually used
# in each checkpoint ("model_kwargs") so that inference rebuilds the same network.
DEFAULT_CHANNELS = (16, 32, 64, 128)
DEFAULT_STRIDES = ((1, 2, 2), (1, 2, 2), (2, 2, 2))
DEFAULT_NUM_RES_UNITS = 2
DEFAULT_DROPOUT = 0.1


def model_fn(
    device,
    n_classes=3,
    channels=DEFAULT_CHANNELS,
    strides=DEFAULT_STRIDES,
    num_res_units=DEFAULT_NUM_RES_UNITS,
    dropout=DEFAULT_DROPOUT,
):
    """
    Anisotropic 3D UNet (MONAI), one input channel, ``n_classes`` output logits.

    With the default strides the first two downsampling steps are XY-only
    (1,2,2), respecting the ~4-6x coarser Z sampling of the data; the third
    downsamples all dimensions (2,2,2). Inputs therefore need Z divisible by 2
    and Y/X divisible by 8. Instance norm is used throughout: 3D batch sizes are
    too small for meaningful batch-norm statistics.
    """
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=n_classes,
        channels=tuple(channels),
        strides=tuple(tuple(s) for s in strides),
        num_res_units=num_res_units,
        dropout=dropout,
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
