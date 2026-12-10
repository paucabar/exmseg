# exmseg

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25073055.svg)](https://doi.org/10.5281/zenodo.25073055)

3D semantic segmentation of mitochondria and nuclei in expansion microscopy
(ExM) volumes stained with an NHS ester, using an anisotropic 3D U-Net
(MONAI / PyTorch).

Two models were trained with this code for the paper, both used to
pre-segment volumes that were then corrected by hand:

- **Mitochondria** (`mito_3d_border_8vol`): labels every voxel as background,
  mitochondrion interior or mitochondrion boundary. The boundary class is there
  to separate touching mitochondria when the semantic map is converted into
  individual objects (instances).
- **Nuclei** (`nucleus_3d_ds3_8vol`): labels every voxel as background or
  nucleus; works on volumes downsampled 3x in XY.

The conversion to instances and all downstream analysis live in the companion
repository [exm-mito-analysis](https://github.com/paucabar/exm-mito-analysis).

This repository contains:

- `exmseg predict`: whole-volume inference with a trained model (the path used
  for the published models);
- `exmseg convert` / `prepare` / `train`: building training data from QuPath
  annotations and training a model;
- `exmseg export-bioimageio`: an approximate [BioImage.IO](https://bioimage.io)
  package of a model (see [BioImage.IO package](#bioimageio-package));
- `configs/mito_3d_border_8vol.yaml`, `configs/nucleus_3d_ds3_8vol.yaml`: every
  parameter of the two published models.

## Installation

Requires Python 3.11 and, for practical speed, an NVIDIA GPU. Tested only on
Windows 11 with an RTX 5070 (12 GB) in the environment the model was trained in;
a fresh installation from these files has not been tested.

```bash
git clone https://github.com/paucabar/exmseg.git
cd exmseg
conda env create -f environment.yml     # PyTorch 2.7.1 + CUDA 12.8, MONAI 1.5.1, ...
conda activate exmseg
```

Or, in an existing environment that already has a suitable PyTorch:

```bash
pip install -e .                 # add ".[bioimageio]" for the BioImage.IO export, ".[test]" for pytest
```

`environment.yml` is derived from the environment used for training (see the
comments in the file); `env/training_env_pip_freeze.txt` is the complete
package list of that environment.

All commands below are run from the repository root as `python -m exmseg ...`
(after `pip install`, the shorter `exmseg ...` works too).

## Quick start: segment a volume with the published models

1. Download `best_weights_model.pth` of the mitochondria and/or nucleus model
   from the Zenodo record of the paper (DOI: *to be added*; see
   [Model distribution](#model-distribution-zenodo)).
2. Export the NHS-ester channel of your image as a TIFF (see [Input](#input)).
3. Run:

```bash
python -m exmseg predict \
    --weights path/to/best_weights_model.pth \
    --input my_volume.tif \
    --output my_volume_pred.tif
```

Several inputs can be given at once (`--input a.tif b.tif --output out_folder/`).
The output is a uint8 ImageJ TIFF with the voxel calibration of the input:

| value | class |
|---|---|
| 0 | background |
| 1 | mitochondrion interior |
| 2 | mitochondrion boundary (thin shell around each object) |

A 70 x 2040 x 2040 volume takes about 25 s on an RTX 5070.

For the **nucleus model**, pass its config so that the volume is downsampled
3x in XY and tiled with the nucleus training tile size (both are required for
this model; give the native-resolution volume, as for mitochondria):

```bash
python -m exmseg predict     --weights path/to/nucleus/best_weights_model.pth     --config configs/nucleus_3d_ds3_8vol.yaml     --input my_volume.tif     --output my_volume_nucleus_pred.tif
```

(equivalent to `--xy_downsample 3 --patch_size 16 256 256`). The output has the
native shape and calibration of the input, values 0 = background, 1 = nucleus.
It takes about 30 s for a 70 x 2040 x 2040 volume.

### Input

- One channel, NHS-ester (pan-protein) stain, expanded sample, Airyscan-processed
  confocal z-stack, at native resolution (do not resample).
- TIFF, `ZYX` or `ZCYX` (ImageJ hyperstack order; `--channel` selects the
  channel, default 0). Any integer type; the training data were uint16.
- Voxel size of the training data (expanded-sample units): XY 0.050-0.064 µm,
  Z 0.24-0.32 µm at native resolution (the nucleus model sees these volumes
  downsampled 3x in XY: 0.149-0.193 µm). Both models have also been applied to
  a volume with XY 0.041 µm, Z 0.21 µm. Data far outside this range will likely
  need retraining or resampling.
- No pre-processing needed: the whole volume is clipped to its 1st-99th
  intensity percentile and scaled to [0, 1] internally.

**CZI files** cannot be read directly (no CZI reader is a dependency). Export the
NHS-ester channel to TIFF in Fiji: *File > Import > Bio-Formats* (open the CZI as a
hyperstack), *Image > Duplicate...* the NHS-ester channel with all slices, then
*File > Save As > Tiff...*. Check *Image > Properties* that the voxel size was kept.

### From semantic labels to individual mitochondria

Use `label_instances(semantic, has_border=True)` in `mitoexm/segmentation.py`
of exm-mito-analysis: connected components of the interior class (with the boundary
class removed), then boundary voxels are reassigned to the nearest object by a
watershed. Raw predictions contain many objects of only a few voxels, so
remove small objects before analysing objects one by one. The same is true of
the nucleus model (many small false-positive components); exm-mito-analysis
filters nucleus components by volume and solidity (`filter_nucleus_by_volume`)
before they are curated.

### Inference options

| option | default (mitochondria model) | meaning |
|---|---|---|
| `--patch_size Z Y X` | 16 512 512 | sliding-window size; keep equal to the training tile size (nucleus model: 16 256 256) |
| `--overlap` | 0.25 | overlap between windows (Gaussian-weighted blending) |
| `--sw_batch_size` | 1 | windows per forward pass (GPU memory) |
| `--xy_downsample` | 1.0 | downsample XY before inference and upsample the class probabilities back to native size before the argmax; must match the training data (nucleus model: 3) |
| `--channel` | 0 | channel of a ZCYX input |
| `--deterministic` | off | deterministic cuDNN kernels (see Limitations) |
| `--save_probabilities` | off | also write the softmax probabilities (`*_probs.npy`, C x Z x Y x X, float32; large) |
| `--config` | - | take defaults from the `predict` section of a YAML config |

Existing output files are never overwritten unless `--overwrite` is given.

## The published models

### Mitochondria: `mito_3d_border_8vol`

Model `mito_3d_border_8vol` (file `best_weights_model.pth`, 4.8 MB, SHA-256
`64ddb4062713f3e3549901757b7b76efc66f3b5a0d43292045b65f6498314ee6`).
All values below are in `configs/mito_3d_border_8vol.yaml` and the frozen
training records in `reference/mito_3d_border_8vol/`.

- Architecture: MONAI `UNet`, 3D, channels (16, 32, 64, 128), strides
  (1,2,2), (1,2,2), (2,2,2) (the first two downsample XY only, because Z is
  sampled ~4-6x more coarsely than XY), 2 residual units, dropout 0.1, instance
  normalisation; 1 input channel, 3 output classes.
- Training data: 8 annotated volumes (QuPath annotations of individual
  mitochondria, exported as interior + boundary label images with QuPath's
  boundary-label option; the export script in exm-mito-analysis,
  `qupath-scripts/export_semantic_mito_zstack.groovy`, sets a 2-px boundary at
  native resolution, but the settings of the actual export are not recorded
  separately). From each volume 400 random
  tiles of 16 x 512 x 512 voxels, half centred on a foreground voxel; 3,200 tiles
  in total, split 80/20 into training and validation at tile level.
- Training: DiceCE loss (Dice on foreground classes only, softmax), weight 0.5
  each, class weights [0.1, 0.6, 0.3] (background, interior, boundary); Adam,
  learning rate 1e-3, ReduceLROnPlateau on validation loss (factor 0.5, patience
  50, minimum 1e-6); batch size 2; bfloat16 mixed precision; gradient-norm
  clipping at 1.0; augmentation by random flips, 90-degree XY rotations,
  Gaussian noise, Gaussian smoothing and contrast changes; 300 epochs.
- Selected checkpoint: highest mean foreground validation Dice, epoch 289:
  Dice interior 0.808, boundary 0.418, mean 0.613 (validation loss 0.153). See
  [Limitations](#limitations) for why these are optimistic.

Only 5 of the 8 training volumes are publicly released; the other 3 come from a
culture condition that is not part of the paper and are withheld. The released
config lists the 5 released volumes.

### Nuclei: `nucleus_3d_ds3_8vol`

Model `nucleus_3d_ds3_8vol` (file `best_weights_model.pth`, 4.8 MB, SHA-256
`3fd76b4f4b029fc09ed4427033f3281a194116d64c535eac674d202a1feae92b`).
All values below are in `configs/nucleus_3d_ds3_8vol.yaml` and the frozen
training records in `reference/nucleus_3d_ds3_8vol/`.

What it is for: in the paper, nuclei were annotated in the same way as
mitochondria, with this model as a pre-segmentation that was then corrected by
hand. Its raw output is not an analysis result.

- Input: the same NHS-ester volume as the mitochondria model, at native
  resolution. Output: uint8 labels at native shape and calibration, 0 =
  background, 1 = nucleus (no boundary class).
- Resolution ("ds3"): the model works at 3x lower XY resolution than the
  images (Z unchanged), because a nucleus is several hundred pixels wide at
  native resolution. The training volumes were exported from QuPath at
  downsample 3 (image and labels together, per slice); `exmseg predict
  --xy_downsample 3` downsamples the native volume in XY (Gaussian
  anti-aliasing, linear interpolation), runs the model and upsamples the class
  probabilities back to native size before the argmax. The two resampling
  methods (QuPath for training, SciPy for prediction) are similar but not
  identical.
- Architecture: identical to the mitochondria model, with 2 output classes.
- Training data: the same 8 volumes as the mitochondria model, with nuclei
  annotated in QuPath and exported at downsample 3. From each volume 400 random
  tiles of 16 x 256 x 256 voxels (at ds3), half centred on a foreground voxel;
  3,200 tiles in total, split 80/20 at tile level.
- Training: as for the mitochondria model except: class weights [0.2006,
  0.7994] (background, nucleus); batch size 8; all tiles cached in RAM; early
  stopping after 50 epochs without a mean-Dice gain of 0.001 (it stopped at
  epoch 287 of 300).
- Selected checkpoint: highest validation Dice, epoch 276: nucleus Dice 0.969
  (validation loss 0.117). Same caveat as for mitochondria: validation tiles
  come from the training volumes.

As for the mitochondria model, 3 of the 8 training volumes (`bn_*`, a culture
condition that is not part of the paper) are withheld; the released config
lists the 5 released volumes.

Check of the released prediction path: on one paper volume not used for
training (70 x 2040 x 2040), `exmseg predict` with this config reproduces the
raw nucleus prediction that was made for curation at the time (August 2026)
up to GPU run-to-run variation (3,227 of 291 M voxels differ, Dice 0.99997,
the same as between two repeated runs; with `--deterministic`, 6,385 voxels,
Dice 0.99994). With a 16 x 512 x 512 window instead, 10 M voxels differ, so the
window size matters for this model.

## Training your own model

### 1. Annotate and export

Annotate mitochondria (or another organelle) in QuPath and export, for each
image, per-slice label images and the paired raw image slices at the same
downsample, named `<sample>_z000.ome.tif`, `<sample>_z001.ome.tif`, ... (label
values: 0 background, 1 object, and optionally a boundary value). Every
unlabelled voxel counts as background: crop the export to fully annotated regions.

### 2. Convert to per-sample folders

```bash
python -m exmseg convert \
    --labels_dir export/labels --images_dir export/images \
    --raw_dir raw_tifs --output_dir data/mito_3d_border \
    --downsample 1.0 --border_value 2
```

`raw_dir` holds the native-resolution ImageJ TIFF of each image
(`<sample>.tif`), used only to read the voxel size. Result:

```
data/mito_3d_border/<sample>/image.tif
data/mito_3d_border/<sample>/labels/01_interior.tif
data/mito_3d_border/<sample>/labels/02_border.tif
```

Class indices follow the alphabetical order of the label file names, hence the
`01_`/`02_` prefixes. Any folder with this layout can be used, whatever tool made it.

### 3. Prepare tiles and train

Copy `configs/mito_3d_border_8vol.yaml` to e.g. `configs/my_model.local.yaml`
(`*.local.yaml` files are git-ignored), edit `prepare.data_root`,
`prepare.samples` and output folders, then:

```bash
python -m exmseg prepare --config configs/my_model.local.yaml
python -m exmseg train   --config configs/my_model.local.yaml
```

`prepare` writes `train_tiles/`, `val_tiles/`, `manifest.csv` and
`data_config.json`. At 16 x 512 x 512, each tile is ~37 MB on disk (float64
image), so 400 tiles per volume need ~15 GB per volume. With
`cache_dataset: true` all tiles are held in RAM (~50 MB each), so the published
setting is `false`.

`train` writes to `train.output_dir`: `best_weights_model.pth`,
`last_epoch_model.pth`, `model_checkpoint.pth.tar` (resume with `--resume`),
`training_log.csv`, `training_config.json` and plots. Neither command writes
into a non-empty output folder.

To retrain the published recipe on the released data, use
`configs/mito_3d_border_8vol.yaml` as is with `--data_root` pointing at the
released per-sample folders. This reproduces the recipe, not the published
weights: the tiles depend on every volume in the list (one random generator is
shared across volumes), and 3 training volumes are withheld.

## BioImage.IO package

`python -m exmseg export-bioimageio` writes a BioImage.IO (spec 0.5) package
with TorchScript weights; the result passes `bioimageio.core` `test_model`.
It is an **approximation** of `exmseg predict`, not an equivalent:
the consumer software chooses tiling (no Gaussian-blended 16 x 512 x 512
windows), the network runs in float32 instead of bfloat16, and the 1st-99th
percentile normalisation is declared as preprocessing, which matches only if
percentiles are computed over the whole volume. On one 16 x 512 x 512 crop, the
package output reached Dice 0.70 (interior) / 0.60 (boundary) against
`exmseg predict` with whole-volume normalisation, and 0.44 / 0.30 with
percentiles computed on the crop. Use `exmseg predict` for anything that must
match the published analyses.

```bash
python -m exmseg export-bioimageio --weights best_weights_model.pth \
    --test_image some_volume.tif --output_dir bioimageio_mito \
    --pixel_size_xy 0.0497 --pixel_size_z 0.2595 \
    --n_classes 3 --class_names mito_interior mito_border --validate
```

## Limitations

- **Validation is not held-out.** For both models, training and validation
  tiles are drawn from the same 8 volumes and can overlap in space, so the
  validation Dice values are optimistic and do not measure performance on new
  images.
- **Boundary class.** Boundary Dice is low (0.42) because the class is only a
  few voxels thin; its purpose is to open gaps between touching objects, not to delineate
  membranes.
- **Training data.** 8 volumes from one lab, one stain (NHS ester), one
  microscope type, one expansion protocol. Expect to fine-tune or retrain for
  other conditions. 3 of the 8 volumes are withheld (see above).
- **Nucleus model.** Works at 3x lower XY resolution, so nuclear boundaries
  are only as precise as the upsampled ds3 prediction; it must be run with
  `--xy_downsample 3 --patch_size 16 256 256` (or its config). Raw predictions
  contain many small false-positive components; it predicts every nucleus in
  the field of view, including those of cells that were not annotated.
- **Run-to-run variation on GPU.** With default cuDNN settings, repeated GPU
  runs differ in a few voxels per million (non-deterministic kernels). Use
  `--deterministic` for bit-identical repeats.
- **Training is not bit-reproducible**, even with a fixed seed (random
  augmentation streams, DataLoader workers, cuDNN).
- Both models were used as annotation aids in the paper: the analysed masks
  were corrected by hand (see the paper's Methods).

## Model distribution (Zenodo)

Planned (nothing uploaded yet): one Zenodo record with both models, each in its
own folder with a model card:

```
exmseg_mito_3d_border_8vol/          exmseg_nucleus_3d_ds3_8vol/
  README.md (model card)               README.md (model card)
  best_weights_model.pth               best_weights_model.pth
  config/<model>.yaml                  config/<model>.yaml
  records/training_config.json         records/training_config.json
  records/training_log.csv             records/training_log.csv
  records/data_config.json             records/data_config.json
  records/manifest.csv                 records/manifest.csv
  checksums.sha256                     checksums.sha256
```

The model card states what the model is, how it was used (pre-segmentation for
manual curation), inputs (native-resolution NHS-ester volume; for the nucleus
model `--xy_downsample 3 --patch_size 16 256 256`), outputs, the limitations
above, the withheld training volumes, and the exmseg version/commit used.
`data_config.json` and `manifest.csv` name the 3 withheld volumes; whether they
are deposited as is or with names redacted is still to be decided. Model
weights are licensed CC-BY-4.0; the code is Apache-2.0.

## Repository layout

```
exmseg/              Python package (cli.py = command-line entry point)
  inference.py       sliding-window inference
  conversion.py      QuPath export -> per-sample folders
  data_preparation/  tile extraction and train/val split
  training/          training loop and TrainingConfig
  utils/             model, loss, metrics, plots
  export_utils/      BioImage.IO export
configs/             YAML configs (published models)
reference/           frozen training records of the published models
env/                 package list of the training environment
tests/               unit tests, CLI smoke test, opt-in GPU regression test
notebooks/           tile inspection notebook (optional, uses napari)
archive/             superseded scripts (reference only)
```

## Tests

```bash
python -m pytest tests
```

Unit and smoke tests run on CPU in seconds. `tests/test_regression.py` compares
a prediction of the published mitochondria model with a frozen reference volume; it runs
only when the environment variables described in the file are set.

## Citation

See `CITATION.cff`. Software: release v1.0.0 is archived on Zenodo,
https://doi.org/10.5281/zenodo.25073056 (all versions: https://doi.org/10.5281/zenodo.25073055).
The paper reference and the Zenodo DOI of the model weights will be added later.

## License

Code: Apache License 2.0 (`LICENSE`). Model weights (Zenodo): CC-BY-4.0.
