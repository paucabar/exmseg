"""
Run a trained exmseg model on an unseen raw volume, producing a predicted
semantic label TIFF (0=background, 1=class1, 2=class2, ...) for review/
refinement in QuPath (see mito-exm-render/qupath-scripts/import_predicted_labels.groovy).

Uses MONAI's sliding_window_inference rather than exmseg/pipeline.py's Pipeline
wrapper: Pipeline was built for BioImage.IO export test tensors (small, fixed
size), not full unseen volumes, which can be far larger than a training patch
and would risk OOM in a single forward pass. Sliding-window tiles the volume
at the training patch size with overlap-blending, avoiding that.

Usage:
    python scripts/predict_volume.py \\
        --weights runs/exm_run5_512px_weighted_bf16/best_weights_model.pth \\
        --input_image D:\\path\\to\\raw_unseen_volume.tif \\
        --output D:\\path\\to\\prediction.tif \\
        --patch_size 16 512 512
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
import torch
from monai.inferers import sliding_window_inference
from scipy.ndimage import gaussian_filter, zoom

from exmseg.utils import model_fn


def read_imagej_scale(image_path: str | Path) -> tuple[float, float]:
    """Return (xy_pixel_um, z_spacing_um) parsed from ImageJ TIFF metadata."""
    with tifffile.TiffFile(image_path) as t:
        meta = t.imagej_metadata or {}
        z_spacing = float(meta.get("spacing", 1.0))
        xy_res_tag = t.pages[0].tags.get("XResolution")
        if xy_res_tag is not None:
            num, den = xy_res_tag.value
            xy_pixel_um = den / num  # pixels/µm → µm/pixel
        else:
            xy_pixel_um = 1.0
    return xy_pixel_um, z_spacing


def normalise_volume(image: np.ndarray) -> np.ndarray:
    """Clip to 1st-99th percentile and scale to [0, 1] — must match training normalisation."""
    lo, hi = np.percentile(image, 1), np.percentile(image, 99)
    if hi == lo:
        return np.zeros_like(image, dtype=np.float32)
    # np.percentile returns float64 scalars; float32_array - float64_scalar silently
    # promotes to float64, which crashes under bf16 autocast later. Force float32.
    return np.clip((image.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def downsample_volume_xy(volume: np.ndarray, factor: float) -> np.ndarray:
    """Anti-aliased downsample in XY only (Z untouched) -- same recipe used
    throughout this project (matches skimage rescale(..., anti_aliasing=True)'s
    sigma formula, and exmseg2d's predict_2d_volume.py downsample_2d)."""
    if factor == 1.0:
        return volume
    sigma = max(0.0, (factor - 1) / 2)
    smoothed = gaussian_filter(volume.astype(np.float32), sigma=(0, sigma, sigma))
    return zoom(smoothed, (1, 1 / factor, 1 / factor), order=1)


def upsample_probs_xy(probs: np.ndarray, native_h: int, native_w: int) -> np.ndarray:
    """Upsample per-class PROBABILITIES (not argmaxed labels) back to native XY
    resolution before thresholding -- smoother boundaries than upsampling
    discrete labels, same principle already applied in exmseg2d's 2D pipeline.
    `probs` is (C, D, H, W)."""
    _, d, h, w = probs.shape
    if h == native_h and w == native_w:
        return probs
    return np.stack([
        zoom(probs[c], (1, native_h / h, native_w / w), order=1)
        for c in range(probs.shape[0])
    ])


def load_channel0(path: Path) -> np.ndarray:
    """Load a raw volume, taking channel 0 (NHS) if multi-channel — matches
    prepare_exmseg_data.py's convention."""
    raw = tifffile.imread(str(path))
    if raw.ndim == 4:      # (Z, C, Y, X)
        return raw[:, 0]
    elif raw.ndim == 3:    # (Z, Y, X) — already single-channel
        return raw
    raise ValueError(f"Unexpected volume shape {raw.shape} for {path.name}")


def main():
    parser = argparse.ArgumentParser(description="Predict semantic labels for an unseen ExM volume")
    parser.add_argument("--weights", type=Path, required=True, help="Path to best_weights_model.pth")
    parser.add_argument("--input_image", type=Path, required=True,
                        help="Raw volume TIF (channel 0 = NHS if multi-channel)")
    parser.add_argument("--output", type=Path, required=True, help="Output prediction TIF path")
    parser.add_argument("--n_classes", type=int, default=3,
                        help="Fallback if not recorded in the checkpoint")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[16, 512, 512],
                        metavar=("D", "H", "W"),
                        help="Sliding-window size — should match the training patch size")
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--sw_batch_size", type=int, default=1)
    parser.add_argument("--xy_downsample", type=float, default=1.0,
                         help="Must match the downsample factor used for this organelle's training data. "
                              "Downsamples the input volume in XY before inference, upsamples PROBABILITIES "
                              "back to native XY resolution before the final argmax.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print(f"Loading weights from {args.weights}")
    checkpoint = torch.load(str(args.weights), map_location=device, weights_only=False)
    n_classes = checkpoint.get("n_classes", args.n_classes)
    model = model_fn(device, n_classes=n_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print(f"Model loaded, n_classes={n_classes}")

    print(f"Loading {args.input_image}")
    xy_pixel_um, z_spacing_um = read_imagej_scale(args.input_image)
    image = load_channel0(args.input_image)
    print(f"Volume shape: {image.shape}, scale: xy={xy_pixel_um:.5f} µm/px, z={z_spacing_um:.5f} µm/slice")

    native_h, native_w = image.shape[1], image.shape[2]
    working_image = downsample_volume_xy(image, args.xy_downsample)
    if args.xy_downsample != 1.0:
        print(f"Downsampled to working resolution {working_image.shape} (xy_downsample={args.xy_downsample})")

    image_norm = normalise_volume(working_image)
    x = torch.from_numpy(image_norm).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,D,H,W)

    print(f"Running sliding-window inference (patch={tuple(args.patch_size)}, overlap={args.overlap})...")
    with torch.no_grad(), torch.amp.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
        logits = sliding_window_inference(
            x, roi_size=tuple(args.patch_size), sw_batch_size=args.sw_batch_size,
            predictor=model, overlap=args.overlap, mode="gaussian",
        )
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()  # (C,D,H,W)

    probs = upsample_probs_xy(probs, native_h, native_w)
    prediction = probs.argmax(axis=0).astype(np.uint8)  # (D,H,W), native resolution

    counts = {int(v): int((prediction == v).sum()) for v in np.unique(prediction)}
    print(f"Prediction shape: {prediction.shape}, voxel counts per class: {counts}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(args.output), prediction,
        imagej=True,
        resolution=(1 / xy_pixel_um, 1 / xy_pixel_um),
        metadata={"spacing": z_spacing_um, "unit": "um", "axes": "ZYX"},
    )
    print(f"Saved prediction -> {args.output}")


if __name__ == "__main__":
    main()
