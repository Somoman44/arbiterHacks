import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from captures.app.main import create_app
from captures.src.infer import CLASS_NAMES

ONNX_PATH = Path("Colab/milestone3/best_milestone2.onnx")


def _make_png_bytes(width: int = 256, height: int = 256) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint(tmp_path: Path) -> None:
    app = create_app(onnx_path=ONNX_PATH, tau=0.70, review_dir=tmp_path / "review")
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["tau"] == 0.70


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="Exported ONNX model not found")
def test_predict_routes_low_confidence_to_review(tmp_path: Path) -> None:
    review_dir = tmp_path / "review"
    app = create_app(onnx_path=ONNX_PATH, tau=0.999, review_dir=review_dir)
    client = TestClient(app)

    resp = client.post(
        "/predict",
        files={"file": ("frame.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["routed_bin"] == "review"
    assert set(body["probs"].keys()) == set(CLASS_NAMES)
    assert np.isclose(sum(body["probs"].values()), 1.0, atol=1e-4)
    assert len(list(review_dir.glob("*.jpg"))) == 1


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="Exported ONNX model not found")
def test_predict_accepts_above_threshold(tmp_path: Path) -> None:
    review_dir = tmp_path / "review"
    app = create_app(onnx_path=ONNX_PATH, tau=0.0, review_dir=review_dir)
    client = TestClient(app)

    resp = client.post(
        "/predict",
        files={"file": ("frame.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["routed_bin"] == body["raw_class"]
    assert not review_dir.exists()


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="Exported ONNX model not found")
def test_predict_rejects_invalid_image(tmp_path: Path) -> None:
    app = create_app(onnx_path=ONNX_PATH, tau=0.70, review_dir=tmp_path / "review")
    client = TestClient(app)
    resp = client.post(
        "/predict",
        files={"file": ("bad.txt", b"not-an-image", "text/plain")},
    )
    assert resp.status_code == 400
