# archive/

Superseded entry-point scripts, kept for reference. They are not part of the
supported interface and may not run against the current package. Use
`python -m exmseg <command>` instead (see the main README).

| Script | Status | Replaced by |
|---|---|---|
| `scripts/prepare_organelle_zstack_data.py` | used to build the per-sample folders for the published mitochondria model | `exmseg convert` (`exmseg/conversion.py`) |
| `scripts/prepare_data.py` | used to prepare the published model's tiles | `exmseg prepare` |
| `scripts/train_model.py` | used to train the published model | `exmseg train` |
| `scripts/predict_volume.py` | reference inference script at the time of publication | `exmseg predict` (`exmseg/inference.py`) |
| `scripts/export_bioimageio.py` | early BioImage.IO export (no preprocessing in the RDF, test tile from training data) | `exmseg export-bioimageio` |
| `scripts/prepare_exmseg_data.py` | earlier converter for a combined mitochondria + nucleus model; not used for the published model | - |

The exact code state that trained the published model is commit `bb0c5ed`
("Snapshot of working tree used to train mito_3d_border_8vol") on the
`release-prep` branch. `exmseg predict` produces labels identical to
`scripts/predict_volume.py` at that commit (checked with deterministic cuDNN
settings on two volumes; `tests/test_regression.py` repeats this check).
