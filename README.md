# Smart-Bin Classifier

A 6-class waste classifier (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) with confidence-gated `"review"` routing to prevent recycling contamination, packaged as a zero-PyTorch CPU ONNX Runtime service for `linux/amd64` and `linux/arm64` edge devices.

![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-005CED)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)
![Docker](https://img.shields.io/badge/Docker-amd64%20%7C%20arm64-2496ED)
![Streamlit](https://img.shields.io/badge/Streamlit-Demo-FF4B4B)

---

## Demo & Visuals

<p align="center">
  <img src="assets/smart-bin.gif" alt="Smart-Bin Classifier Demo" width="760" />
</p>

| Milestone 1 — Sample Predictions | Milestone 2 — Training Curves & LR |
| :---: | :---: |
| <img src="Colab/milestone1/pred_grid.png" alt="Milestone 1 Sample Predictions" width="420" /> | <img src="Colab/milestone2/training_curves_m2.png" alt="Milestone 2 Training Curves and LR" width="420" /> |
| *Baseline validation predictions (79.25% val acc)* | *Loss, accuracy & cosine LR schedule* |

| Milestone 2 — Confusion Matrix | Milestone 3 — Purity vs. Coverage |
| :---: | :---: |
| <img src="Colab/milestone2/confusion_matrix_m2.png" alt="Milestone 2 Confusion Matrix" width="420" /> | <img src="Colab/milestone3/purity_coverage_m3.png" alt="Milestone 3 Purity vs. Coverage" width="420" /> |
| *Per-class predictions after class weighting* | *Recyclable purity vs. coverage (&tau; = 0.70)* |

---

## Architecture & Data Contract

You give the system a photo of a single piece of waste. It predicts one of **6 categories** (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`). If the model is **confident enough**, it routes the item to that bin; if it is **unsure**, it routes the item to `"review"` to avoid contaminating a recycling batch.

![Smart-Bin Model Architecture](assets/smart_bin_model_architecture.svg)

### Step-by-Step Walkthrough

1. **Prepare the Image (`captures/src/infer.py`):** Pure `Pillow` + `NumPy` preprocessing matches `timm` validation transforms (`crop_pct=0.95` bicubic resize, center-crop to `256 × 256`, scale to `0.0–1.0`, ImageNet mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]` normalization, and transpose to NCHW). No `torch` or `timm` is required at inference time.
2. **Feature Extractor (`timm/mobilenetv4_conv_medium.e500_r256_in1k`):** A lightweight, CPU-friendly CNN pretrained on ImageNet (1,000 everyday objects). Fine-tuning it lets the model reuse strong visual features (edges, textures, shininess, shapes) instead of learning from scratch.
3. **Classification Head (6 Outputs):** The original 1,000-class output layer is replaced with a 6-class linear head producing raw scores (`logits`), one per waste category.
4. **Probabilities (`Softmax`):** Numerically stable `softmax` turns the 6 raw scores into probabilities between `0` and `1` that sum to `1.0`. The highest probability is `confidence`, and its label is `raw_class`.
5. **Confidence-Based Routing (`tau = 0.70`):** If `confidence >= 0.70`, `routed_bin = raw_class`. Otherwise, `routed_bin = "review"`, and the FastAPI service saves the frame as a JPEG into `REVIEW_DIR` (`review_queue/`) for audits and future retraining.

### How the Model Is Trained

| Component | Choice | Plain-Language Reason |
| :--- | :--- | :--- |
| **Data Split** | Stratified 80/20 (`SEED=42`) | Keeps the same class proportions in train and validation for fair comparisons across milestones. |
| **Loss Function** | Weighted `CrossEntropyLoss` | Measures prediction error while giving rare classes like `trash` (137 images) more weight than common ones like `paper` (594 images), computed from the training split only. |
| **Optimizer** | `AdamW` | Adjusts model weights smoothly while gently discouraging overfitting. |
| **LR Schedule** | `CosineAnnealingLR` (`eta_min=1e-6`) | Gradually lowers the learning rate over 15–20 epochs so the model settles cleanly instead of overshooting. |
| **Checkpointing** | Best validation accuracy (or macro-F1), optional early stopping (`patience=5`) | Keeps the strongest version of the model seen during training. |

### Production Inference (Zero-PyTorch Edge Stack)

Training uses **PyTorch + `timm`**, then the best Milestone 2 checkpoint is exported to `best_milestone2.onnx` (`opset_version=17`, dynamic batch axis) and served with `onnxruntime` (`CPUExecutionProvider`) inside a minimal `python:3.12-slim` Docker image targeting `linux/amd64` and `linux/arm64`.

### Shape Contract Summary

| Stage | Input Shape & Dtype | Output Shape & Dtype |
| :--- | :--- | :--- |
| Raw camera frame | — | `(H, W, 3) uint8` |
| `preprocess_frame()` | `(H, W, 3) uint8` | `(1, 3, 256, 256) float32` |
| ONNX model (`"images"` → `"logits"`) | `(B, 3, 256, 256) float32` | `(B, 6) float32` |
| `softmax()` | `(6,) float32` | `(6,) float32` (sums to `1.0`) |
| Routing decision | `probs (6,) float32`, `tau = 0.70` | `{raw_class, routed_bin, confidence, probs}` |

---

## Milestone Progression & Results

Full specifications live in [SPEC.md](SPEC.md).

| Milestone | Focus | Key Metric(s) | Artifact |
| --- | --- | --- | --- |
| **M1** | Baseline `timm/mobilenetv4_conv_medium.e500_r256_in1k` (`AdamW`, `CrossEntropyLoss`) | Val acc: **79.25%** (epoch 4/5, `val_loss=0.6561`) | [confusion_matrix.png](Colab/milestone1/confusion_matrix.png) |
| **M2** | `CosineAnnealingLR` + class-weighted loss (`trash`: 137 vs `paper`: 594; weights `[0.95, 0.85, 0.94, 0.78, 0.87, 1.62]`) | `TODO: val acc, macro-F1, trash recall` | [training_curves_m2.png](Colab/milestone2/training_curves_m2.png) |
| **M3** | Purity vs. coverage threshold sweep (`tau = 0.70`) + ONNX export (`opset=17`, `33.67 MB`) | PyTorch vs ONNX `max_abs_diff = 1.49e-06` (`TODO: purity & coverage @ 0.70`) | [purity_coverage_m3.png](Colab/milestone3/purity_coverage_m3.png) |
| **M4** | Pure-NumPy/Pillow edge predictor, FastAPI service, multi-arch `python:3.12-slim` Docker image | `TODO: image size, CPU latency` | [Dockerfile](Dockerfile) |

---

## Quickstart

### 1. Docker (Edge API)

```bash
docker pull somo44/smart-bin:1.0
docker run --rm -p 8000:8000 somo44/smart-bin:1.0
```

Default environment variables configured in [Dockerfile](Dockerfile):

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` | `/app/models/best_milestone2.onnx` | Path to the ONNX model file |
| `CONFIDENCE_TAU` | `0.70` | Confidence threshold below which frames route to `"review"` |
| `REVIEW_DIR` | `/app/review_queue` | Directory where `"review"`-routed frames are saved as JPEGs |

Smoke-test the running service:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@sample.jpg"
```

### 2. Local API (No Docker)

```bash
pip install -r requirements-edge.txt
uvicorn captures.app.main:app --host 0.0.0.0 --port 8000
```

### 3. Streamlit Showcase

```bash
streamlit run streamlit_app.py
```

---

## API Reference

Implemented in [captures/app/main.py](captures/app/main.py).

### `GET /health`

Returns service status, model load state, and active confidence threshold:

```json
{
  "status": "ok",
  "model_loaded": true,
  "tau": 0.7
}
```

### `POST /predict`

Accepts a multipart image upload (`file`). Returns `400` for invalid images and `503` if the model file is missing.

```json
{
  "raw_class": "cardboard",
  "routed_bin": "review",
  "confidence": 0.355471,
  "probs": {
    "cardboard": 0.355471,
    "glass": 0.195247,
    "metal": 0.255276,
    "paper": 0.066656,
    "plastic": 0.102259,
    "trash": 0.02509
  }
}
```

When `routed_bin == "review"`, the uploaded RGB frame is saved as a JPEG in `REVIEW_DIR` (`<timestamp>_<raw_class>_<confidence>_<id>.jpg`) for contamination audits.

---

## Repository Layout

```text
.
├── captures/
│   ├── src/infer.py            # Zero-PyTorch Pillow/NumPy preprocessing + ONNX predictor
│   ├── app/main.py             # FastAPI service (/health, /predict, review queue)
│   └── notebooks/              # Milestone 1–3 training & ONNX export notebooks
├── Colab/
│   ├── milestone1/             # Baseline checkpoint, confusion matrix, prediction grid
│   ├── milestone2/             # Stabilized checkpoint, training curves, confusion matrix
│   └── milestone3/             # best_milestone2.onnx (33.67 MB), purity/coverage plot
├── tests/
│   ├── test_infer.py           # Preprocessing, softmax, ONNX routing & timm parity tests
│   └── test_app.py             # FastAPI TestClient contract tests
├── streamlit_app.py            # Interactive showcase app
├── Dockerfile                  # Minimal python:3.12-slim CPU edge image
├── requirements-edge.txt       # Edge runtime dependencies (no torch/timm)
└── SPEC.md                     # Milestone specifications and verification criteria
```

---

## Verification & Tests

Run the test suite:

```bash
pytest
```

What the tests verify:
- **Preprocessing contract (`tests/test_infer.py`):** `(H, W, 3) uint8 -> (1, 3, 256, 256) float32`, plus parity against `timm` `val_transform` (`max_abs_diff < 1e-5`, skipped if `timm` is not installed in the edge venv).
- **Probability & routing contract (`tests/test_infer.py`):** Output shape `(6,) float32`, probabilities summing to `1.0`, default `tau = 0.70`, and low-confidence inputs routing to `"review"`.
- **API contract (`tests/test_app.py`):** `GET /health`, `POST /predict` routing + JPEG persistence into `review_queue/`, threshold pass-through, and `400` on invalid uploads.

---

## Limitations & Next Steps

- **Class imbalance & dataset size:** `trash` is underrepresented (137 samples vs. 594 for `paper`), which limits recall even with class-weighted loss.
- **Single-object assumption:** Frames are classified as a single centered item without multi-object detection or background rejection.
- **Next steps:** INT8 quantization to shrink the `33.67 MB` FP32 ONNX model and speed up CPU inference, latency benchmarking on ARM64 hardware, and active-learning loops fed by `review_queue/`.
