import csv
import json
import random
from pathlib import Path

import numpy as np
import tifffile


def normalise_volume(image: np.ndarray) -> np.ndarray:
    """Clip to the 1st-99th percentile of the whole volume and scale to [0, 1].

    Note on dtype: ``np.percentile`` returns float64 scalars, so with NumPy >= 2
    the result is float64 (the published training tiles are float64); with
    NumPy 1.x it would be float32. Values are cast to float32 before entering
    the model (dataset and inference), so this does not change predictions.
    Inference uses this same function (``exmseg.inference``).
    """
    lo, hi = np.percentile(image, 1), np.percentile(image, 99)
    if hi == lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def load_semantic_label(labels_dir: Path) -> tuple[np.ndarray, list[str]]:
    """
    Build a multi-class semantic label from per-organelle TIFF files.

    Files in labels_dir are sorted alphabetically; class indices are assigned
    1, 2, 3, ... in that order. Any nonzero pixel in a label file → foreground.
    Conflicts (pixel claimed by two classes) resolved by higher class index winning.

    Returns
    -------
    semantic : (Z, Y, X) uint8 array with values 0, 1, ..., N
    class_names : list of organelle names (alphabetical order, 1-indexed)
    """
    label_files = sorted(labels_dir.glob("*.tif"))
    if not label_files:
        raise FileNotFoundError(f"No .tif files found in {labels_dir}")

    ref = tifffile.imread(str(label_files[0]))
    semantic = np.zeros(ref.shape, dtype=np.uint8)
    class_names = []

    for class_idx, fpath in enumerate(label_files, start=1):
        lbl = tifffile.imread(str(fpath))
        if lbl.shape != ref.shape:
            raise ValueError(f"Shape mismatch: {fpath.name} {lbl.shape} vs {ref.shape}")
        semantic[lbl > 0] = class_idx
        class_names.append(fpath.stem)

    return semantic, class_names


def extract_patches(
    image: np.ndarray,
    semantic: np.ndarray,
    n_patches: int,
    patch_depth: int,
    patch_height: int,
    patch_width: int,
    pos_fraction: float = 0.5,
    rng: np.random.Generator = None,
) -> list[dict]:
    """
    Extract random 3D patches from a volume pair.

    Half of patches are centred on a foreground voxel (pos_fraction), the
    other half on a background voxel. This compensates for the large background
    fraction typical in organelle segmentation data.

    Returns a list of dicts with keys "image" (float32) and "label" (uint8).
    """
    if rng is None:
        rng = np.random.default_rng()

    D, H, W = image.shape
    pd, ph, pw = patch_depth, patch_height, patch_width

    if D < pd or H < ph or W < pw:
        raise ValueError(
            f"Volume {image.shape} is smaller than patch size ({pd},{ph},{pw})"
        )

    fg_coords = np.argwhere(semantic > 0)
    bg_coords = np.argwhere(semantic == 0)

    n_pos = int(n_patches * pos_fraction)
    n_neg = n_patches - n_pos

    # Clip coordinates so patch stays within bounds
    def sample_patch_centres(coords, n):
        if len(coords) == 0 or n == 0:
            return []
        chosen = coords[rng.choice(len(coords), size=n, replace=True)]
        z = np.clip(chosen[:, 0], pd // 2, D - pd // 2)
        y = np.clip(chosen[:, 1], ph // 2, H - ph // 2)
        x = np.clip(chosen[:, 2], pw // 2, W - pw // 2)
        return list(zip(z, y, x))

    centres = sample_patch_centres(fg_coords, n_pos) + sample_patch_centres(bg_coords, n_neg)

    patches = []
    for z, y, x in centres:
        z0, y0, x0 = z - pd // 2, y - ph // 2, x - pw // 2
        img_patch = image[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw].copy()
        lbl_patch = semantic[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw].copy()
        patches.append({"image": img_patch, "label": lbl_patch})

    return patches


def prepare_dataset(
    data_dirs: list[Path],
    output_dir: Path,
    n_patches_per_volume: int = 400,
    patch_depth: int = 16,
    patch_height: int = 128,
    patch_width: int = 128,
    val_fraction: float = 0.2,
    seed: int = 42,
    pos_fraction: float = 0.5,
):
    """
    Main data preparation pipeline.

    A single random generator (``seed``) is shared across all volumes, in the
    order given, and also drives the final shuffle. The train/val split is
    made at TILE level over the pooled tiles of all volumes, so validation
    tiles come from the same volumes as (and can overlap spatially with)
    training tiles: validation Dice is therefore optimistic, not a held-out
    estimate. Adding, removing or reordering a volume changes every tile.

    For each dataset directory:
      - Loads image.tif and labels/ → semantic label
      - Normalises image to [0, 1]
      - Extracts n_patches_per_volume random 3D patches
      - Saves patches as .npy files to output_dir/{train,val}_tiles/

    Returns a config dict summarising preparation parameters.
    """
    rng = np.random.default_rng(seed)

    train_dir = output_dir / "train_tiles"
    val_dir = output_dir / "val_tiles"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Patches are written to disk immediately, one volume at a time, rather
    # than accumulated as pixel arrays across every volume before any of them
    # are saved -- at large patch sizes x several volumes that accumulation
    # alone could reach tens of GB of RAM before a single file was written
    # (hit in practice: a 512x512x16, 4-volume run peaked past 25GB and was
    # still growing when killed). Only lightweight metadata (filename,
    # source) is kept in memory across volumes; the final shuffle/train-val
    # split operates on that metadata and just renames already-written files
    # into their final location (a filesystem move, not a reload), so the
    # split semantics are unchanged.
    tmp_dir = output_dir / "_tmp_patches"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    patch_meta = []
    class_names_global = None
    global_idx = 0

    for ds_dir in data_dirs:
        ds_dir = Path(ds_dir)
        image_path = ds_dir / "image.tif"
        labels_dir = ds_dir / "labels"

        if not image_path.exists():
            raise FileNotFoundError(f"image.tif not found in {ds_dir}")
        if not labels_dir.is_dir():
            raise FileNotFoundError(f"labels/ directory not found in {ds_dir}")

        print(f"Processing {ds_dir.name} ...")
        image = tifffile.imread(str(image_path))
        image = normalise_volume(image)

        semantic, class_names = load_semantic_label(labels_dir)

        if class_names_global is None:
            class_names_global = class_names
        elif class_names_global != class_names:
            raise ValueError(
                f"Class names in {ds_dir.name} ({class_names}) differ from "
                f"previous datasets ({class_names_global}). All datasets must "
                f"have the same organelle labels in the same order."
            )

        counts = {name: int((semantic == i).sum()) for i, name in enumerate(class_names, 1)}
        counts["background"] = int((semantic == 0).sum())
        print(f"  Volume: {image.shape} | Classes: {counts}")

        patches = extract_patches(
            image, semantic, n_patches_per_volume,
            patch_depth, patch_height, patch_width,
            pos_fraction=pos_fraction,
            rng=rng,
        )
        for patch in patches:
            tmp_fname = f"{global_idx:06d}.npy"
            np.save(str(tmp_dir / tmp_fname), {"image": patch["image"], "label": patch["label"]})
            patch_meta.append({"tmp_filename": tmp_fname, "source": ds_dir.name})
            global_idx += 1
        del patches  # this volume's patch arrays are on disk now; drop them before the next volume

    # Shuffle and split -- metadata only, no pixel arrays touched
    rng.shuffle(patch_meta)
    n_val = max(1, int(len(patch_meta) * val_fraction))
    val_meta = patch_meta[:n_val]
    train_meta = patch_meta[n_val:]

    print(f"\nTotal patches: {len(patch_meta)} | Train: {len(train_meta)} | Val: {len(val_meta)}")

    manifest_rows = []
    for split, meta_list, split_dir in [
        ("train", train_meta, train_dir),
        ("val", val_meta, val_dir),
    ]:
        for i, meta in enumerate(meta_list):
            fname = f"{meta['source']}_{split}_{i:04d}.npy"
            (tmp_dir / meta["tmp_filename"]).rename(split_dir / fname)
            manifest_rows.append({
                "split": split,
                "filename": fname,
                "source": meta["source"],
            })

    tmp_dir.rmdir()  # empty now -- every file has been moved into train_tiles/ or val_tiles/

    # Write manifest and config
    manifest_path = output_dir / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "filename", "source"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    config = {
        "class_names": class_names_global,
        "n_classes": len(class_names_global) + 1,  # +1 for background
        "patch_depth": patch_depth,
        "patch_height": patch_height,
        "patch_width": patch_width,
        "n_patches_per_volume": n_patches_per_volume,
        "val_fraction": val_fraction,
        "seed": seed,
        "pos_fraction": pos_fraction,
        "n_train": len(train_meta),
        "n_val": len(val_meta),
        "sources": [str(d) for d in data_dirs],
    }
    with open(output_dir / "data_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"Manifest: {manifest_path}")
    print(f"Config:   {output_dir / 'data_config.json'}")
    return config
