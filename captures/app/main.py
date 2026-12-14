from datetime import datetime, timezone
import io
import os
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
import numpy as np
from PIL import Image, UnidentifiedImageError

from captures.src.infer import SmartBinPredictor

DEFAULT_MODEL_PATH = Path("Colab/milestone3/best_milestone2.onnx")
DEFAULT_TAU = 0.70
DEFAULT_REVIEW_DIR = Path("review_queue")


def _save_review_frame(image_rgb: np.ndarray, review_dir: Path, raw_class: str, confidence: float) -> Path:
    """Persist an uncertain frame as JPEG for contamination audit/retraining."""
    review_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{ts}_{raw_class}_{confidence:.2f}_{uuid4().hex[:6]}.jpg"
    out_path = review_dir / filename
    Image.fromarray(image_rgb, mode="RGB").save(out_path, format="JPEG", quality=92)
    return out_path


def create_app(
    onnx_path: Path | None = None,
    tau: float | None = None,
    review_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI smart-bin inference app."""
    resolved_model = onnx_path or Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    resolved_tau = tau if tau is not None else float(os.getenv("CONFIDENCE_TAU", str(DEFAULT_TAU)))
    resolved_review_dir = review_dir or Path(os.getenv("REVIEW_DIR", str(DEFAULT_REVIEW_DIR)))

    app = FastAPI(title="Smart-Bin Edge Classifier", version="1.0.0")
    predictor = SmartBinPredictor(resolved_model, tau=resolved_tau) if resolved_model.exists() else None

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model_loaded": predictor is not None,
            "tau": resolved_tau,
        }

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)) -> dict[str, object]:
        if predictor is None:
            raise HTTPException(status_code=503, detail=f"Model not found at {resolved_model}")

        raw_bytes = await file.read()
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                image_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)  # (H, W, 3) uint8
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid image file") from exc

        result = predictor.predict(image_rgb)
        raw_class = str(result["raw_class"])
        routed_bin = str(result["routed_bin"])
        confidence = float(result["confidence"])
        probs = result["probs"]  # (6,) float32

        if routed_bin == "review":
            _save_review_frame(image_rgb, resolved_review_dir, raw_class, confidence)

        return {
            "raw_class": raw_class,
            "routed_bin": routed_bin,
            "confidence": round(confidence, 6),
            "probs": {
                name: round(float(p), 6)
                for name, p in zip(predictor.class_names, probs)
            },
        }

    return app


app = create_app()
