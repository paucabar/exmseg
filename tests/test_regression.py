"""Regression test against frozen predictions of the published model (slow, GPU, opt-in).

Set these environment variables to run it (skipped otherwise):

  EXMSEG_REGRESSION_WEIGHTS   path to best_weights_model.pth of mito_3d_border_8vol
  EXMSEG_REGRESSION_INPUT     raw input TIFF
  EXMSEG_REGRESSION_EXPECTED  reference label TIFF made from the same input with the
                              snapshot code (commit bb0c5ed, scripts/predict_volume.py)
                              under deterministic cuDNN settings

The prediction is run with --deterministic and must be identical voxel by voxel.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile

from exmseg.cli import main

ENV = ("EXMSEG_REGRESSION_WEIGHTS", "EXMSEG_REGRESSION_INPUT", "EXMSEG_REGRESSION_EXPECTED")


@pytest.mark.skipif(not all(os.environ.get(k) for k in ENV), reason="regression inputs not configured")
def test_prediction_identical_to_reference(tmp_path):
    weights, inp, expected = (Path(os.environ[k]) for k in ENV)
    out = tmp_path / "pred.tif"
    main(["predict", "--weights", str(weights), "--input", str(inp), "--output", str(out), "--deterministic"])
    np.testing.assert_array_equal(tifffile.imread(out), tifffile.imread(expected))
