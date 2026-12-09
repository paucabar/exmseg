"""Export a trained exmseg model as a BioImage.IO (spec v0.5) package.

The package is an APPROXIMATION of the reference inference path
(``exmseg predict`` / ``exmseg.inference``), not a bit-exact equivalent:

* The TorchScript weights wrap the UNet in ``exmseg.pipeline.Pipeline`` (pad to
  a valid size, forward pass, argmax, crop). Whatever tensor the consumer
  software passes is processed in one forward pass; tiling, overlap and
  blending are left to the consumer, whereas ``exmseg predict`` uses MONAI
  sliding windows of 16x512x512 with 25 % overlap and Gaussian blending.
* The forward pass runs in float32; ``exmseg predict`` uses bfloat16 autocast.
* Normalisation is declared as BioImage.IO preprocessing (``scale_range`` with
  the 1st/99th percentiles, then ``clip`` to [0, 1]). It matches
  ``exmseg predict`` only if the consumer computes the percentiles over the
  whole volume (``exmseg predict`` does); per-tile percentiles give different
  values. ``scale_range`` also adds eps=1e-6 to the denominator.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from bioimageio.spec import save_bioimageio_package
from bioimageio.spec.model.v0_5 import (
    Author,
    AxisId,
    BatchAxis,
    ChannelAxis,
    CiteEntry,
    ClipDescr,
    ClipKwargs,
    Doi,
    EnsureDtypeDescr,
    EnsureDtypeKwargs,
    FileDescr,
    HttpUrl,
    Identifier,
    InputTensorDescr,
    IntervalOrRatioDataDescr,
    LicenseId,
    ModelDescr,
    OutputTensorDescr,
    ParameterizedSize,
    ScaleRangeDescr,
    ScaleRangeKwargs,
    SizeReference,
    SpaceInputAxis,
    SpaceOutputAxis,
    TensorId,
    TorchscriptWeightsDescr,
    WeightsDescr,
)

from exmseg.export_utils.config import BioimageioExportConfig
from exmseg.inference import load_model
from exmseg.io import load_channel
from exmseg.pipeline import Pipeline

# BioImage.IO preprocessing equivalent to exmseg.data_preparation.normalise_volume
LOWER_PERCENTILE = 1.0
UPPER_PERCENTILE = 99.0
SCALE_RANGE_EPS = 1e-6


def _normalise_like_bioimageio(x: np.ndarray) -> np.ndarray:
    """scale_range(1st/99th percentile, eps) + clip(0, 1), as declared in the package."""
    lo, hi = np.percentile(x, LOWER_PERCENTILE), np.percentile(x, UPPER_PERCENTILE)
    return np.clip((x.astype(np.float32) - lo) / (hi - lo + SCALE_RANGE_EPS), 0.0, 1.0).astype(np.float32)


def _crop_test_volume(volume: np.ndarray, crop) -> np.ndarray:
    if crop is None:
        dz, dy, dx = (min(16, volume.shape[0]), min(512, volume.shape[1]), min(512, volume.shape[2]))
        z0, y0, x0 = [(s - d) // 2 for s, d in zip(volume.shape, (dz, dy, dx))]
    else:
        z0, y0, x0, dz, dy, dx = crop
    return volume[z0:z0 + dz, y0:y0 + dy, x0:x0 + dx]


def _generate_cover(image: np.ndarray, prediction: np.ndarray, save_path: str):
    """Save a 2-panel cover: middle Z slice of the image | coloured prediction overlay."""
    z = image.shape[0] // 2
    img_sl, pred_sl = image[z], prediction[z]
    n_classes = int(pred_sl.max()) + 1
    palette = np.zeros((max(n_classes, 3), 4), dtype=np.float32)
    tab = plt.cm.tab10.colors
    for c in range(1, n_classes):
        r, g, b = tab[(c - 1) % len(tab)]
        palette[c] = [r, g, b, 0.6]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_sl, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Image (mid Z slice)", fontsize=10)
    axes[1].imshow(img_sl, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(palette[pred_sl.astype(np.int32)])
    axes[1].set_title("Prediction", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_readme(config: BioimageioExportConfig, path: Path):
    classes = ", ".join(f"{i} {n}" for i, n in enumerate(config.class_names, 1))
    lines = [
        f"# {config.model_name} {config.model_version}",
        "",
        "Anisotropic 3D U-Net (MONAI) for semantic segmentation of organelles in expansion",
        "microscopy volumes stained with an NHS ester (exmseg).",
        "",
        f"- Classes: 0 background, {classes}",
        f"- Training voxel size (expanded sample): XY {config.pixel_size_xy:.4f} µm, Z {config.pixel_size_z:.4f} µm",
        "- Input: one channel (NHS ester), ZYX, at native resolution. Normalisation is declared as",
        "  preprocessing (1st/99th percentile scaling, clipped to [0, 1]).",
        "- Output: class index per voxel (stored as float32).",
        "",
        "## Approximation note",
        "",
        "This package approximates the reference inference of the exmseg repository",
        "(`python -m exmseg predict`), which normalises with percentiles of the whole volume and",
        "uses sliding windows of 16x512x512 voxels, 25 % overlap, Gaussian blending and bfloat16.",
        "Here the consumer software decides the tiling, the forward pass runs in float32, and",
        "percentiles may be computed per tile. Use the repository for results that must match",
        "published analyses.",
        "",
        f"Code: {config.git_repo}",
        "",
        f"License: {config.license_id}",
    ]
    if config.citation_text or config.citation_doi:
        lines += ["", "## Citation", ""]
        if config.citation_text:
            lines.append(config.citation_text)
        if config.citation_doi:
            lines.append(f"DOI: https://doi.org/{config.citation_doi}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_bioimageio(config: BioimageioExportConfig):
    """Export an exmseg model to a BioImage.IO v0.5 package (zip) in ``config.output_dir``."""
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, _ = load_model(config.model_path, device="cpu", n_classes_fallback=config.n_classes)
    pipeline = Pipeline(model).eval()
    scripted = torch.jit.script(pipeline)
    weights_path = out / "weights.pt"
    torch.jit.save(scripted, str(weights_path))

    # Test tensors: raw crop (input as the consumer passes it) and the output
    # after the declared preprocessing + scripted pipeline.
    raw = np.ascontiguousarray(_crop_test_volume(load_channel(config.test_image_path, 0), config.test_crop))
    # (1, 1, Z, Y, X) raw intensities as float32: in spec v0.5 `data` describes the tensor the
    # weights receive after preprocessing, so the input is declared float32 (values unchanged)
    input_np = raw[np.newaxis, np.newaxis].astype(np.float32)
    image_norm = _normalise_like_bioimageio(raw)
    with torch.no_grad():
        output_np = scripted(torch.from_numpy(image_norm[np.newaxis, np.newaxis])).numpy().astype(np.float32)
    np.save(out / "test-input.npy", input_np)
    np.save(out / "test-output.npy", output_np)

    cover_path = out / "cover.png"
    _generate_cover(image_norm, output_np[0, 0], str(cover_path))
    readme_path = out / "README.md"
    _write_readme(config, readme_path)

    spatial = [("z", config.pixel_size_z, 4), ("y", config.pixel_size_xy, 16), ("x", config.pixel_size_xy, 16)]
    input_descr = InputTensorDescr(
        id=TensorId("raw"),
        axes=[BatchAxis(), ChannelAxis(id=AxisId("channel"), channel_names=[Identifier("nhs_ester")])]
        + [SpaceInputAxis(id=AxisId(a), size=ParameterizedSize(min=step, step=step), scale=s, unit="micrometer")
           for a, s, step in spatial],
        data=IntervalOrRatioDataDescr(type="float32"),
        test_tensor=FileDescr(source=out / "test-input.npy"),
        preprocessing=[
            EnsureDtypeDescr(kwargs=EnsureDtypeKwargs(dtype="float32")),
            ScaleRangeDescr(kwargs=ScaleRangeKwargs(
                axes=[AxisId("z"), AxisId("y"), AxisId("x")],
                min_percentile=LOWER_PERCENTILE, max_percentile=UPPER_PERCENTILE, eps=SCALE_RANGE_EPS)),
            ClipDescr(kwargs=ClipKwargs(min=0.0, max=1.0)),
        ],
    )
    output_descr = OutputTensorDescr(
        id=TensorId("semantic"),
        axes=[BatchAxis(), ChannelAxis(id=AxisId("channel"), channel_names=[Identifier("class_index")])]
        + [SpaceOutputAxis(id=AxisId(a), size=SizeReference(tensor_id=TensorId("raw"), axis_id=AxisId(a)),
                           scale=s, unit="micrometer") for a, s, _ in spatial],
        test_tensor=FileDescr(source=out / "test-output.npy"),
    )

    cite = []
    if config.citation_text:
        doi = Doi(config.citation_doi) if config.citation_doi else None
        cite.append(CiteEntry(text=config.citation_text, doi=doi))

    model_descr = ModelDescr(
        name=config.model_name,
        version=config.model_version,
        description="3D semantic segmentation of organelles in NHS-ester expansion microscopy volumes ("
                    + ", ".join(config.class_names) + "); approximation of the exmseg reference inference.",
        authors=[Author(name=name) for name in config.author_names],
        license=LicenseId(config.license_id),
        documentation=readme_path,
        covers=[cover_path],
        git_repo=HttpUrl(config.git_repo),
        inputs=[input_descr],
        outputs=[output_descr],
        weights=WeightsDescr(torchscript=TorchscriptWeightsDescr(
            source=weights_path, pytorch_version=torch.__version__.split("+")[0])),
        cite=cite,
        config={"exmseg": {
            "pixel_size_xy": config.pixel_size_xy,
            "pixel_size_z": config.pixel_size_z,
            "n_classes": config.n_classes,
            "class_names": config.class_names,
            "reference_inference": {"patch_size": [16, 512, 512], "overlap": 0.25,
                                    "blend_mode": "gaussian", "autocast": "bfloat16"},
        }},
    )

    zip_path = out / f"{config.model_name}-{config.model_version}.zip"
    package_path = save_bioimageio_package(model_descr, output_path=zip_path)
    print(f"Saved BioImage.IO package: {package_path}")

    if config.validate:
        from bioimageio.core import test_model
        summary = test_model(package_path, weight_format="torchscript")
        # summary.display() uses emoji that fail on some Windows consoles; print plainly
        for detail in summary.details:
            print(f"  [{detail.status}] {detail.name}")
            for err in detail.errors:
                print(f"      error: {err.msg}")
        print(f"Validation status: {summary.status}")
    return package_path
