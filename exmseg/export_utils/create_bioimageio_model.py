import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from bioimageio.spec import save_bioimageio_package
from bioimageio.spec.model.v0_5 import (
    Author,
    AxisId,
    BatchAxis,
    ChannelAxis,
    CiteEntry,
    Doi,
    FileDescr,
    HttpUrl,
    Identifier,
    InputTensorDescr,
    IntervalOrRatioDataDescr,
    LicenseId,
    ModelDescr,
    OutputTensorDescr,
    ParameterizedSize,
    RelativeFilePath,
    SizeReference,
    SpaceInputAxis,
    SpaceOutputAxis,
    TensorId,
    TorchscriptWeightsDescr,
    WeightsDescr,
)

from exmseg.export_utils.config import BioimageioExportConfig
from exmseg.pipeline import Pipeline
from exmseg.utils.model_building import model_fn


def _load_model(model_path: str, n_classes: int, device: str = "cpu"):
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = model_fn(device=device, n_classes=n_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def _generate_cover(image: np.ndarray, prediction: np.ndarray, save_path: str, class_names: list):
    """Save a 2-panel cover: middle Z slice of image | coloured prediction overlay."""
    D = image.shape[0]
    z = D // 2
    img_sl = image[z]
    pred_sl = prediction[z]

    n_classes = int(pred_sl.max()) + 1
    palette = np.zeros((max(n_classes, 3), 4), dtype=np.float32)
    tab = plt.cm.tab10.colors
    for c in range(1, n_classes):
        r, g, b = tab[(c - 1) % len(tab)]
        palette[c] = [r, g, b, 0.6]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_sl, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Image (mid Z slice)", fontsize=10)
    axes[0].axis("off")
    axes[1].imshow(img_sl, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(palette[pred_sl.astype(np.int32)])
    axes[1].set_title("Prediction", fontsize=10)
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_readme(config: BioimageioExportConfig) -> str:
    readme_path = os.path.join(config.output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(f"# {config.model_name} {config.model_version}\n\n")
        f.write("Semantic 3D segmentation model for ExM organelles (exmseg).\n\n")
        f.write(f"**Classes:** background + {', '.join(config.class_names)}\n\n")
        f.write(f"**Pixel size XY:** {config.pixel_size_xy:.4f} µm/px\n")
        f.write(f"**Pixel size Z:** {config.pixel_size_z:.4f} µm/slice\n\n")
        f.write(f"**License:** {config.license_id}\n\n")
        if config.citation_text or config.citation_doi:
            f.write("## Citation\n")
            if config.citation_text:
                f.write(f"{config.citation_text}\n\n")
            if config.citation_doi:
                f.write(f"DOI: [{config.citation_doi}](https://doi.org/{config.citation_doi})\n\n")
        if config.author_names:
            f.write("## Authors\n")
            for name in config.author_names:
                f.write(f"- {name}\n")
    return "README.md"


def export_bioimageio(config: BioimageioExportConfig):
    """Export an exmseg model to a BioImage.IO v0.5 package."""
    os.makedirs(config.output_dir, exist_ok=True)

    model = _load_model(config.model_path, config.n_classes)
    pipeline = Pipeline(model)
    pipeline.eval()

    # Prepare test input from a .npy tile: (1, 1, D, H, W)
    raw = np.load(config.test_tile_path, allow_pickle=True).item()
    image = raw["image"].astype(np.float32)   # (D, H, W)
    input_np = image[np.newaxis, np.newaxis]   # (1, 1, D, H, W)
    input_tensor = torch.from_numpy(input_np)

    # Script and save
    scripted = torch.jit.script(pipeline)
    weights_path = os.path.join(config.output_dir, "weights.pt")
    torch.jit.save(scripted, weights_path)

    # Test tensors
    np.save(os.path.join(config.output_dir, "test-input.npy"), input_np)
    with torch.no_grad():
        output_tensor = scripted(input_tensor)
    output_np = output_tensor.detach().cpu().numpy().astype(np.float32)
    np.save(os.path.join(config.output_dir, "test-output.npy"), output_np)

    # Cover image
    prediction = output_np[0, 0]   # (D, H, W)
    cover_path = os.path.join(config.output_dir, "cover.png")
    _generate_cover(image, prediction, cover_path, config.class_names)

    readme_filename = _write_readme(config)

    D, H, W = image.shape

    input_descr = InputTensorDescr(
        id=TensorId("raw"),
        axes=[
            BatchAxis(),
            ChannelAxis(id=AxisId("channel"), channel_names=[Identifier("gray")]),
            SpaceInputAxis(id=AxisId("z"), size=ParameterizedSize(min=4, step=4),
                           scale=config.pixel_size_z, unit="micrometer"),
            SpaceInputAxis(id=AxisId("y"), size=ParameterizedSize(min=16, step=16),
                           scale=config.pixel_size_xy, unit="micrometer"),
            SpaceInputAxis(id=AxisId("x"), size=ParameterizedSize(min=16, step=16),
                           scale=config.pixel_size_xy, unit="micrometer"),
        ],
        data=IntervalOrRatioDataDescr(type="float32"),
        test_tensor=FileDescr(source=os.path.join(config.output_dir, "test-input.npy")),
    )

    output_descr = OutputTensorDescr(
        id=TensorId("semantic"),
        axes=[
            BatchAxis(),
            ChannelAxis(id=AxisId("channel"),
                        channel_names=[Identifier("semantic_class_index")]),
            SpaceOutputAxis(id=AxisId("z"),
                            size=SizeReference(tensor_id=TensorId("raw"), axis_id=AxisId("z")),
                            scale=config.pixel_size_z, unit="micrometer"),
            SpaceOutputAxis(id=AxisId("y"),
                            size=SizeReference(tensor_id=TensorId("raw"), axis_id=AxisId("y")),
                            scale=config.pixel_size_xy, unit="micrometer"),
            SpaceOutputAxis(id=AxisId("x"),
                            size=SizeReference(tensor_id=TensorId("raw"), axis_id=AxisId("x")),
                            scale=config.pixel_size_xy, unit="micrometer"),
        ],
        test_tensor=FileDescr(source=os.path.join(config.output_dir, "test-output.npy")),
    )

    cite = []
    if config.citation_text:
        doi = Doi(config.citation_doi) if config.citation_doi else None
        cite.append(CiteEntry(text=config.citation_text, doi=doi))

    model_descr = ModelDescr(
        name=config.model_name,
        version=config.model_version,
        description=f"3D semantic segmentation of ExM organelles: {', '.join(config.class_names)}.",
        authors=[Author(name=name) for name in config.author_names],
        license=LicenseId(config.license_id),
        documentation=RelativeFilePath(Path(os.path.relpath(
            os.path.join(config.output_dir, readme_filename)
        ))),
        covers=[cover_path],
        git_repo=HttpUrl("https://github.com/paucabar/exmseg"),
        inputs=[input_descr],
        outputs=[output_descr],
        weights=WeightsDescr(
            torchscript=TorchscriptWeightsDescr(
                source=RelativeFilePath(Path(os.path.relpath(weights_path))),
                pytorch_version=torch.__version__,
            )
        ),
        cite=cite,
        config={
            "pixel_size_xy": config.pixel_size_xy,
            "pixel_size_z": config.pixel_size_z,
            "n_classes": config.n_classes,
            "class_names": config.class_names,
        },
    )

    zip_path = Path(config.output_dir) / f"{config.model_name}-{config.model_version}.zip"
    package_path = save_bioimageio_package(model_descr, output_path=zip_path)
    print(f"Saved BioImage.IO package: {package_path}")

    if config.validate:
        from bioimageio.core import test_model
        summary = test_model(model_descr, weight_format="torchscript", test_tolerance=1e-2)
        summary.display()
