"""Command-line interface: ``python -m exmseg <command> ...`` (or ``exmseg <command>``).

Commands
--------
convert           QuPath per-slice z-stack export -> per-sample folders (image.tif + labels/)
prepare           per-sample folders -> random 3D training tiles (train_tiles/, val_tiles/)
train             train a model on prepared tiles
predict           semantic segmentation of whole volumes with a trained model
export-bioimageio package a trained model in BioImage.IO format (approximate, see README)

Run ``python -m exmseg <command> -h`` for the options of each command.
"""
import argparse
import json
import sys
from pathlib import Path

PREDICT_SECTION_KEYS = ("channel", "patch_size", "overlap", "sw_batch_size", "xy_downsample")


def _load_cfg(path):
    from exmseg.config_file import load_config
    return load_config(path) if path else {
        "convert": {}, "prepare": {}, "train": {}, "model": {}, "predict": {}}


def _ensure_empty(path: Path, what: str):
    """Refuse to write into a non-empty output folder (never mix or overwrite results)."""
    if path.exists() and any(path.iterdir()):
        sys.exit(f"ERROR: {what} '{path}' already exists and is not empty. "
                 f"Choose a new output folder (existing results are never overwritten).")


# ----------------------------------------------------------------------------- convert
def cmd_convert(args):
    from exmseg.conversion import convert_qupath_export
    c = _load_cfg(args.config)["convert"]
    downsample = args.downsample if args.downsample is not None else c.get("downsample", 1.0)
    border_value = args.border_value if args.border_value is not None else c.get("border_value")
    convert_qupath_export(
        labels_dir=args.labels_dir, images_dir=args.images_dir, raw_dir=args.raw_dir,
        downsample=downsample, output_dir=args.output_dir, border_value=border_value,
    )
    print("Done.")


# ----------------------------------------------------------------------------- prepare
def cmd_prepare(args):
    from exmseg.data_preparation.data_preparation import prepare_dataset
    p = _load_cfg(args.config)["prepare"]
    data_root = Path(args.data_root or p.get("data_root", "."))
    samples = args.samples or p.get("samples")
    if not samples:
        sys.exit("ERROR: no samples given (config prepare.samples or --samples).")
    data_dirs = [data_root / s for s in samples]
    output_dir = Path(args.output_dir or p.get("output_dir", "prepared_data"))
    _ensure_empty(output_dir, "output_dir")
    pd, ph, pw = p.get("patch_size", [16, 512, 512])

    config = prepare_dataset(
        data_dirs=data_dirs,
        output_dir=output_dir,
        n_patches_per_volume=p.get("n_patches_per_volume", 400),
        patch_depth=pd, patch_height=ph, patch_width=pw,
        val_fraction=p.get("val_fraction", 0.2),
        seed=p.get("seed", 42),
        pos_fraction=p.get("pos_fraction", 0.5),
    )
    print(f"\nClasses (1-indexed): {config['class_names']}")
    print(f"n_classes (incl. background): {config['n_classes']}")


# ----------------------------------------------------------------------------- train
def cmd_train(args):
    import torch

    from exmseg.config_file import training_config_from
    from exmseg.training.train import train

    cfg = _load_cfg(args.config)
    config = training_config_from(
        cfg,
        prepared_dir=args.prepared_dir,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        load_checkpoint=args.resume or None,
    )
    data_cfg_path = Path(config.train_dir).parent / "data_config.json"
    if "n_classes" not in cfg["model"] and data_cfg_path.exists():
        config.n_classes = json.loads(data_cfg_path.read_text())["n_classes"]
    if not config.load_checkpoint:
        _ensure_empty(Path(config.output_dir), "output_dir")
    print(f"Training config: {config}")
    train(config)


# ----------------------------------------------------------------------------- predict
def cmd_predict(args):
    import numpy as np
    import torch

    from exmseg.inference import (
        load_model, predict_probabilities, probabilities_to_labels, set_deterministic)
    from exmseg.io import load_channel, read_imagej_scale, write_imagej_volume

    p = _load_cfg(args.config)["predict"]
    opts = {k: p.get(k) for k in PREDICT_SECTION_KEYS}
    for k in PREDICT_SECTION_KEYS:
        if getattr(args, k) is not None:
            opts[k] = getattr(args, k)
    defaults = {"channel": 0, "patch_size": [16, 512, 512], "overlap": 0.25,
                "sw_batch_size": 1, "xy_downsample": 1.0}
    opts = {k: (defaults[k] if v is None else v) for k, v in opts.items()}

    inputs = [Path(x) for x in args.input]
    if len(inputs) > 1 or args.output.suffix.lower() not in (".tif", ".tiff"):
        outputs = [args.output / f"{x.stem}_pred.tif" for x in inputs]
    else:
        outputs = [args.output]
    for out in outputs:
        if out.exists() and not args.overwrite:
            sys.exit(f"ERROR: output '{out}' exists (use --overwrite to replace it).")

    set_deterministic(args.deterministic)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model, n_classes = load_model(args.weights, device)
    print(f"Model loaded from {args.weights}, n_classes={n_classes}")
    print(f"Options: {opts}")

    for inp, out in zip(inputs, outputs):
        xy_um, z_um = read_imagej_scale(inp)
        image = load_channel(inp, opts["channel"])
        print(f"{inp.name}: shape {image.shape}, scale xy={xy_um:.5f} um/px, z={z_um:.5f} um/slice")
        probs = predict_probabilities(
            model, image, device,
            patch_size=opts["patch_size"], overlap=opts["overlap"],
            sw_batch_size=opts["sw_batch_size"], xy_downsample=opts["xy_downsample"],
        )
        labels = probabilities_to_labels(probs)
        counts = {int(v): int((labels == v).sum()) for v in np.unique(labels)}
        print(f"  voxel counts per class: {counts}")
        write_imagej_volume(out, labels, xy_um, z_um)
        print(f"  saved labels -> {out}")
        if args.save_probabilities:
            prob_path = out.with_name(out.stem + "_probs.npy")
            np.save(prob_path, probs.astype(np.float32))
            print(f"  saved probabilities (C,Z,Y,X float32) -> {prob_path}")


# ----------------------------------------------------------------------------- export
def cmd_export_bioimageio(args):
    from exmseg.export_utils.config import BioimageioExportConfig
    from exmseg.export_utils.create_bioimageio_model import export_bioimageio

    class_names = args.class_names
    n_classes = args.n_classes
    if class_names is None or n_classes is None:
        cfg = _load_cfg(args.config)
        n_classes = n_classes or cfg["model"].get("n_classes")
        if class_names is None and n_classes:
            class_names = [f"class_{i}" for i in range(1, n_classes)]
    if not n_classes:
        sys.exit("ERROR: --n_classes (or a config with model.n_classes) is required.")
    _ensure_empty(Path(args.output_dir), "output_dir")
    export_bioimageio(BioimageioExportConfig(
        model_path=args.weights,
        model_name=args.model_name,
        model_version=args.model_version,
        test_image_path=args.test_image,
        test_crop=args.test_crop,
        output_dir=args.output_dir,
        pixel_size_xy=args.pixel_size_xy,
        pixel_size_z=args.pixel_size_z,
        n_classes=n_classes,
        class_names=class_names,
        citation_text=args.citation_text,
        citation_doi=args.citation_doi,
        author_names=args.author_names,
        license_id=args.license_id,
        git_repo=args.git_repo,
        validate=args.validate,
    ))


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="exmseg", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("convert", help="QuPath per-slice export -> per-sample folders")
    s.add_argument("--labels_dir", type=Path, required=True, help="Per-slice label exports <sample>_z###.ome.tif")
    s.add_argument("--images_dir", type=Path, required=True, help="Paired per-slice image exports (same names)")
    s.add_argument("--raw_dir", type=Path, required=True,
                   help="Native-resolution ImageJ TIFFs <sample>.tif, used only for voxel calibration")
    s.add_argument("--output_dir", type=Path, required=True, help="Writes <output_dir>/<sample_slug>/")
    s.add_argument("--downsample", type=float, default=None,
                   help="QuPath export downsample (multiplies native XY pixel size). Default: config or 1.0")
    s.add_argument("--border_value", type=int, default=None,
                   help="Label value of the border class (omit for single-class organelles). Default: config")
    s.add_argument("--config", type=Path, default=None, help="YAML config (uses its `convert` section)")
    s.set_defaults(func=cmd_convert)

    s = sub.add_parser("prepare", help="Per-sample folders -> random 3D training tiles")
    s.add_argument("--config", type=Path, required=True, help="YAML config (uses its `prepare` section)")
    s.add_argument("--data_root", type=Path, default=None, help="Override prepare.data_root")
    s.add_argument("--samples", nargs="+", default=None,
                   help="Override prepare.samples (sub-folder names of data_root, in processing order)")
    s.add_argument("--output_dir", type=Path, default=None, help="Override prepare.output_dir (must be new/empty)")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("train", help="Train a model on prepared tiles")
    s.add_argument("--config", type=Path, required=True, help="YAML config (uses `train` and `model`)")
    s.add_argument("--prepared_dir", type=Path, default=None, help="Override train.prepared_dir")
    s.add_argument("--output_dir", type=str, default=None, help="Override train.output_dir (must be new/empty)")
    s.add_argument("--num_epochs", type=int, default=None)
    s.add_argument("--batch_size", type=int, default=None)
    s.add_argument("--num_workers", type=int, default=None)
    s.add_argument("--device", type=str, default=None, help="cuda / cpu (default: cuda if available)")
    s.add_argument("--resume", action="store_true",
                   help="Resume from <output_dir>/model_checkpoint.pth.tar")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("predict", help="Segment whole volumes with a trained model")
    s.add_argument("--weights", type=Path, required=True, help="best_weights_model.pth")
    s.add_argument("--input", nargs="+", required=True,
                   help="Input TIFF(s): ZYX, or ZCYX (then --channel is used)")
    s.add_argument("--output", type=Path, required=True,
                   help="Output .tif (single input) or folder (writes <input_stem>_pred.tif)")
    s.add_argument("--config", type=Path, default=None,
                   help="YAML config; its `predict` section sets defaults (else the published-model values)")
    s.add_argument("--channel", type=int, default=None, help="Channel of a ZCYX input (default 0)")
    s.add_argument("--patch_size", type=int, nargs=3, default=None, metavar=("Z", "Y", "X"),
                   help="Sliding-window size, should equal the training tile size (default 16 512 512)")
    s.add_argument("--overlap", type=float, default=None, help="Window overlap fraction (default 0.25)")
    s.add_argument("--sw_batch_size", type=int, default=None, help="Windows per forward pass (default 1)")
    s.add_argument("--xy_downsample", type=float, default=None,
                   help="XY downsample before inference; must match the training data (default 1.0)")
    s.add_argument("--device", type=str, default=None, help="cuda / cpu (default: cuda if available)")
    s.add_argument("--deterministic", action="store_true",
                   help="Deterministic cuDNN kernels: bit-identical repeated GPU runs")
    s.add_argument("--save_probabilities", action="store_true",
                   help="Also save softmax probabilities as <output_stem>_probs.npy (C,Z,Y,X float32; large)")
    s.add_argument("--overwrite", action="store_true", help="Replace existing output files")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("export-bioimageio", help="Package a model in BioImage.IO format (approximate)")
    s.add_argument("--weights", type=Path, required=True, help="best_weights_model.pth")
    s.add_argument("--test_image", type=Path, required=True,
                   help="Raw TIFF used to cut the test tensor and cover (ZYX or ZCYX, channel 0)")
    s.add_argument("--test_crop", type=int, nargs=6, default=None,
                   metavar=("Z0", "Y0", "X0", "DZ", "DY", "DX"),
                   help="Crop of the test image used as test tensor (default: centre 16x512x512)")
    s.add_argument("--output_dir", type=Path, required=True, help="Package folder (must be new/empty)")
    s.add_argument("--pixel_size_xy", type=float, required=True, help="XY pixel size of the training data (µm)")
    s.add_argument("--pixel_size_z", type=float, required=True, help="Z spacing of the training data (µm)")
    s.add_argument("--config", type=Path, default=None, help="YAML config (model.n_classes)")
    s.add_argument("--n_classes", type=int, default=None)
    s.add_argument("--class_names", nargs="+", default=None, help="Foreground class names")
    s.add_argument("--model_name", default="exmseg")
    s.add_argument("--model_version", default="0.1.0")
    s.add_argument("--citation_text", default=None)
    s.add_argument("--citation_doi", default=None)
    s.add_argument("--author_names", nargs="+", default=["Pau Carrillo-Barberà"])
    s.add_argument("--license_id", default="CC-BY-4.0")
    s.add_argument("--git_repo", default="https://github.com/paucabar/exmseg")
    s.add_argument("--validate", action="store_true", help="Run bioimageio.core test_model after export")
    s.set_defaults(func=cmd_export_bioimageio)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
