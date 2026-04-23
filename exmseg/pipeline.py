import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad_to_multiple(size: int, multiple: int) -> int:
    remainder = size % multiple
    return 0 if remainder == 0 else multiple - remainder


class Pipeline(nn.Module):
    """
    TorchScript-compatible inference pipeline for 3D semantic segmentation.

    Accepts a normalised (B, 1, D, H, W) float32 volume, pads it so the
    anisotropic UNet can process it without size mismatches, runs the model,
    takes the argmax across the class dimension, and crops back to the original
    input size.

    Returns (B, 1, D, H, W) float32 where each voxel contains the predicted
    class index (0 = background, 1 = class 1, ...).
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, orig_d, orig_h, orig_w = x.shape

        # Padding requirements for strides ((1,2,2),(1,2,2),(2,2,2)):
        #   Z:   1× downsampled → multiple of 2; use 4 for safety
        #   Y/X: 3× downsampled → multiple of 8; use 16 for safety
        pad_d = _pad_to_multiple(orig_d, 4)
        pad_h = _pad_to_multiple(orig_h, 16)
        pad_w = _pad_to_multiple(orig_w, 16)

        x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))

        pred = self.model(x)   # (B, C, D_pad, H_pad, W_pad)

        semantic = pred.float().argmax(dim=1, keepdim=True)   # (B, 1, D_pad, H_pad, W_pad)
        semantic = semantic[:, :, :orig_d, :orig_h, :orig_w]

        return semantic.float()
