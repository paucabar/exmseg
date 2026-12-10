import numpy as np
import torch

from exmseg.inference import load_model, predict_probabilities, probabilities_to_labels
from exmseg.utils.model_building import model_fn


def test_model_output_shape():
    model = model_fn("cpu", n_classes=3).eval()
    with torch.no_grad():
        y = model(torch.zeros(1, 1, 4, 32, 32))
    assert y.shape == (1, 3, 4, 32, 32)


def test_checkpoint_roundtrip_weights_only(tmp_path):
    kwargs = {"channels": [8, 16, 32, 64], "strides": [[1, 2, 2], [1, 2, 2], [2, 2, 2]],
              "num_res_units": 1, "dropout": 0.0}
    model = model_fn("cpu", n_classes=2, **kwargs)
    torch.save({"state_dict": model.state_dict(), "n_classes": 2, "model_kwargs": kwargs}, tmp_path / "w.pth")
    loaded, n_classes = load_model(tmp_path / "w.pth", "cpu")
    assert n_classes == 2
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)


def test_predict_probabilities_small_volume():
    torch.manual_seed(0)
    model = model_fn("cpu", n_classes=3).eval()
    image = np.random.default_rng(0).integers(0, 1000, (6, 40, 48), dtype=np.uint16)
    probs = predict_probabilities(model, image, "cpu", patch_size=(4, 32, 32), overlap=0.25)
    assert probs.shape == (3, 6, 40, 48) and probs.dtype == np.float32
    np.testing.assert_allclose(probs.sum(0), 1.0, atol=1e-5)
    labels = probabilities_to_labels(probs)
    assert labels.dtype == np.uint8 and labels.max() <= 2


def test_xy_downsample_returns_native_size():
    model = model_fn("cpu", n_classes=3).eval()
    image = np.random.default_rng(0).random((4, 64, 64)).astype(np.float32)
    probs = predict_probabilities(model, image, "cpu", patch_size=(4, 32, 32), xy_downsample=2.0)
    assert probs.shape == (3, 4, 64, 64)


def test_xy_downsample_3_two_classes_non_divisible_size():
    """Nucleus-model path: 2 classes, factor 3, native size not divisible by 3."""
    model = model_fn("cpu", n_classes=2).eval()
    image = np.random.default_rng(1).integers(0, 4000, (4, 100, 98)).astype(np.uint16)
    probs = predict_probabilities(model, image, "cpu", patch_size=(4, 32, 32), xy_downsample=3.0)
    assert probs.shape == (2, 4, 100, 98) and probs.dtype == np.float32
    np.testing.assert_allclose(probs.sum(0), 1.0, atol=1e-4)
