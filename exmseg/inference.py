"""Whole-volume inference with a trained exmseg model.

This is the reference inference path used for the published model: the whole
volume is percentile-normalised once, then MONAI sliding-window inference tiles
it at the training patch size with Gaussian-weighted blending of overlapping
tiles, under bfloat16 autocast. Softmax probabilities are argmax-ed into a
uint8 semantic label volume (0 = background, 1 = first class, ...).
"""
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from scipy.ndimage import gaussian_filter, zoom

from exmseg.data_preparation.data_preparation import normalise_volume
from exmseg.utils.model_building import model_fn

# Defaults used for the published model (configs/mito_3d_border_8vol.yaml, `predict` section)
DEFAULT_PATCH_SIZE = (16, 512, 512)
DEFAULT_OVERLAP = 0.25
DEFAULT_SW_BATCH_SIZE = 1
BLEND_MODE = "gaussian"


def set_deterministic(enabled: bool = True):
    """Make GPU inference bit-reproducible between runs.

    With default cuDNN settings, repeated GPU runs differ in a few voxels per
    million (non-deterministic convolution algorithms under bf16). The
    published predictions were made with default settings; enabling this does
    not change the method, only removes that run-to-run jitter.
    """
    if not enabled:
        return
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def load_model(weights_path: str | Path, device: str, n_classes_fallback: int = 3):
    """Load a trained model from a ``best_weights_model.pth`` checkpoint.

    The checkpoint is a dict with ``state_dict``, ``n_classes`` and, for models
    trained with this release, ``model_kwargs`` (architecture). Older
    checkpoints without ``model_kwargs`` use the default architecture, which is
    the one the published model was trained with.
    """
    checkpoint = torch.load(str(weights_path), map_location=device, weights_only=True)
    n_classes = checkpoint.get("n_classes", n_classes_fallback)
    model = model_fn(device, n_classes=n_classes, **checkpoint.get("model_kwargs", {}))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, n_classes


def downsample_volume_xy(volume: np.ndarray, factor: float) -> np.ndarray:
    """Anti-aliased downsample in XY only (Z untouched).

    Gaussian sigma ``(factor - 1) / 2`` as in ``skimage.transform.rescale(...,
    anti_aliasing=True)``, then linear interpolation. ``factor == 1`` is a no-op.
    """
    if factor == 1.0:
        return volume
    sigma = max(0.0, (factor - 1) / 2)
    smoothed = gaussian_filter(volume.astype(np.float32), sigma=(0, sigma, sigma))
    return zoom(smoothed, (1, 1 / factor, 1 / factor), order=1)


def upsample_probs_xy(probs: np.ndarray, native_h: int, native_w: int) -> np.ndarray:
    """Upsample per-class probabilities ``(C, D, H, W)`` back to native XY size.

    Probabilities (not argmax-ed labels) are interpolated, which gives smoother
    boundaries than upsampling discrete labels.
    """
    _, _, h, w = probs.shape
    if h == native_h and w == native_w:
        return probs
    return np.stack([
        zoom(probs[c], (1, native_h / h, native_w / w), order=1)
        for c in range(probs.shape[0])
    ])


def predict_probabilities(
    model: torch.nn.Module,
    image: np.ndarray,
    device: str,
    patch_size=DEFAULT_PATCH_SIZE,
    overlap: float = DEFAULT_OVERLAP,
    sw_batch_size: int = DEFAULT_SW_BATCH_SIZE,
    xy_downsample: float = 1.0,
) -> np.ndarray:
    """Return float32 softmax probabilities ``(C, Z, Y, X)`` at native resolution.

    ``image`` is the raw ``(Z, Y, X)`` volume (any numeric dtype). It is
    optionally downsampled in XY, normalised to [0, 1] with the 1st/99th
    percentiles of the whole (working-resolution) volume, and passed through
    sliding-window inference.
    """
    native_h, native_w = image.shape[1], image.shape[2]
    working_image = downsample_volume_xy(image, xy_downsample)

    # normalise_volume computes in float64 (NumPy >= 2 promotion); cast to
    # float32 for the model, as during training (the dataset casts tiles to float32).
    image_norm = normalise_volume(working_image).astype(np.float32)
    x = torch.from_numpy(image_norm).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,D,H,W)

    with torch.no_grad(), torch.amp.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
        logits = sliding_window_inference(
            x, roi_size=tuple(patch_size), sw_batch_size=sw_batch_size,
            predictor=model, overlap=overlap, mode=BLEND_MODE,
        )
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()  # (C,D,H,W)

    return upsample_probs_xy(probs, native_h, native_w)


def probabilities_to_labels(probs: np.ndarray) -> np.ndarray:
    """Argmax over classes -> uint8 semantic labels ``(Z, Y, X)``."""
    return probs.argmax(axis=0).astype(np.uint8)
