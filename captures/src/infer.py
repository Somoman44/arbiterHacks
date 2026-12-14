from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # (3,) float32
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)   # (3,) float32


def preprocess_frame(
    image_rgb: np.ndarray,
    img_size: int = 256,
    crop_pct: float = 0.95,
) -> np.ndarray:
    """Preprocess an RGB camera frame using Pillow + NumPy (no PyTorch/timm).

    Shape contract: (H, W, 3) uint8 -> (1, 3, 256, 256) float32
    """
    pil_img = Image.fromarray(image_rgb, mode="RGB")  # (H, W, 3) uint8 -> PIL RGB
    w, h = pil_img.size
    target_short = int(round(img_size / crop_pct))
    if w < h:
        new_w = target_short
        new_h = int(round(h * target_short / w))
    else:
        new_h = target_short
        new_w = int(round(w * target_short / h))
    pil_img = pil_img.resize((new_w, new_h), Image.Resampling.BICUBIC)

    left = (new_w - img_size) // 2
    top = (new_h - img_size) // 2
    pil_img = pil_img.crop((left, top, left + img_size, top + img_size))

    arr = np.asarray(pil_img, dtype=np.float32) / 255.0  # (256, 256, 3) float32
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD           # (256, 256, 3) float32
    chw = np.transpose(arr, (2, 0, 1))                   # (3, 256, 256) float32
    return np.expand_dims(chw, axis=0).astype(np.float32)  # (1, 3, 256, 256) float32


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis.

    Shape contract: logits (..., C) float32 -> probs (..., C) float32
    """
    shifted = logits - np.max(logits, axis=-1, keepdims=True)  # prevent exp overflow
    exp_vals = np.exp(shifted)
    return (exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)).astype(np.float32)


class SmartBinPredictor:
    """Edge ONNX predictor with confidence-based routing to 'review'."""

    def __init__(
        self,
        onnx_path: Path,
        tau: float = 0.70,
        class_names: list[str] | None = None,
    ) -> None:
        self.tau = tau
        self.class_names = class_names or CLASS_NAMES
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )

    def predict(self, image_rgb: np.ndarray) -> dict[str, object]:
        """Classify a single RGB frame and route low-confidence items to 'review'.

        Shape contract:
            image_rgb: (H, W, 3) uint8 -> probs: (6,) float32
        """
        x = preprocess_frame(image_rgb)                                # (1, 3, 256, 256) float32
        logits = self.session.run(["logits"], {"images": x})[0]        # (1, 6) float32
        probs = softmax(logits[0])                                     # (6,) float32
        pred_idx = int(np.argmax(probs))
        raw_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        routed_bin = "review" if confidence < self.tau else raw_class
        return {
            "raw_class": raw_class,
            "routed_bin": routed_bin,
            "confidence": confidence,
            "probs": probs,
        }
