from pathlib import Path

import numpy as np
import pytest

from captures.src.infer import CLASS_NAMES, SmartBinPredictor, preprocess_frame, softmax

ONNX_PATH = Path("Colab/milestone3/best_milestone2.onnx")


def test_preprocess_shape_and_dtype() -> None:
    """Verify (H, W, 3) uint8 -> (1, 3, 256, 256) float32 contract."""
    frame = np.random.randint(0, 256, size=(480, 640, 3), dtype=np.uint8)
    tensor = preprocess_frame(frame)
    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == np.float32


def test_softmax_sums_to_one() -> None:
    """Verify softmax output shape, dtype, and probability normalization."""
    logits = np.array([1.0, 2.0, 3.0, 0.5, -1.0, 0.0], dtype=np.float32)  # (6,) float32
    probs = softmax(logits)
    assert probs.shape == (6,)
    assert probs.dtype == np.float32
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert int(np.argmax(probs)) == 2


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="Exported ONNX model not found")
def test_predictor_probs_and_routing() -> None:
    """Verify ONNX output probs sum to 1.0 and low-confidence frames route to 'review'."""
    frame = np.zeros((300, 400, 3), dtype=np.uint8)  # (300, 400, 3) uint8

    strict_predictor = SmartBinPredictor(ONNX_PATH, tau=0.999)
    res_strict = strict_predictor.predict(frame)
    probs = res_strict["probs"]
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (len(CLASS_NAMES),)
    assert probs.dtype == np.float32
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)
    assert res_strict["routed_bin"] == "review"

    permissive_predictor = SmartBinPredictor(ONNX_PATH, tau=0.0)
    res_perm = permissive_predictor.predict(frame)
    assert res_perm["routed_bin"] == res_perm["raw_class"]
