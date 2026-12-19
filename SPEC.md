# Milestone 1: Baseline Classifier

- **Model:** `timm/mobilenetv4_conv_medium.e500_r256_in1k` with `num_classes=6` (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`).
- **Data & Contract:** Load images from `dataset/` with a stratified train/val split (e.g. 80/20, fixed seed). Preprocess with the model's `timm` data config: `(H, W, 3) uint8 -> (B, 3, 256, 256) float32`.
- **Training:** Fine-tune with `CrossEntropyLoss` and `AdamW`; log train/val loss and top-1 accuracy per epoch, saving the best checkpoint.
- **Verification:**
  - `pytest`: verify dataset loading, input/output tensor shapes `(B, 3, 256, 256) -> (B, 6)`, and a single training step.
  - `debug_out/`: save validation confusion matrix and a sample predictions grid image.

# Milestone 2: Stabilized & Imbalance-Aware Fine-Tuning

- **Model & Data Contract:** Keep `timm/mobilenetv4_conv_medium.e500_r256_in1k` (`num_classes=6`), `(H, W, 3) uint8 -> (B, 3, 256, 256) float32`, and the same fixed-seed stratified 80/20 split (`SEED=42`) for an apples-to-apples comparison against Milestone 1 (79.25% val accuracy).
- **LR Scheduler:** Pair `AdamW` with `CosineAnnealingLR` (`T_max=EPOCHS`, `eta_min=1e-6`) so the learning rate decays smoothly instead of overshooting in later epochs.
- **Epochs & Early Stopping:** Train for **15–20 epochs**, saving the best checkpoint by validation accuracy (or macro-F1) with optional early stopping (`patience=5`).
- **Class Imbalance (`trash`: 137 vs. `paper`: 594):** Compute class weights `(6,) float32` from the **training split only** (e.g., inverse frequency or smoothed `1 / sqrt(count)` normalized to mean 1) and pass them to `nn.CrossEntropyLoss(weight=class_weights)`.
- **Verification:**
  - `pytest`: verify class-weight tensor shape `(6,) float32` and positivity, LR decay from the scheduler, and a single weighted training step.
  - `debug_out/`: save updated confusion matrix, train/val loss + LR curve, and per-class metrics (watching `trash` recall/F1).

# Milestone 3: Confidence Refinement & ONNX Export

- **Purity vs. Coverage Study:** Run `best_milestone2.pt` on the validation split (`SEED=42`) to collect logits `(N_val, 6) float32` and probabilities `(N_val, 6) float32`. Sweep confidence thresholds $\tau \in [0.50, 0.95]$ to measure **recyclable bin purity** (accuracy among accepted non-`trash` predictions) vs. **coverage** (fraction accepted without fallback), and pick a target threshold $\tau$.
- **Confidence-Based Routing:** Any prediction with `max(probs) < tau` is routed to `"review"` (or `"trash"` fallback) instead of a recyclable bin, preventing batch contamination.
- **ONNX Packaging & Inference Contract:** Export the trained model to `best_milestone2.onnx` (`opset_version=17`, dynamic batch axis) and wrap it in `captures/src/infer.py` using `onnxruntime`: `(H, W, 3) uint8 -> (1, 3, 256, 256) float32 -> probs (6,) float32` + `{raw_class, routed_bin, confidence}`.
- **Verification:**
  - `pytest`: verify PyTorch vs. ONNX logit parity (`max_abs_diff < 1e-4`), `(H, W, 3) uint8 -> probs (6,) float32` summing to `1.0`, and that a low-confidence input routes to `"review"`.
  - `debug_out/`: save `purity_coverage_m3.png` (purity & coverage vs. $\tau$) and `best_milestone2.onnx`.

# Milestone 4: Edge-Ready Containerized Smart-Bin App

- **Zero-PyTorch Edge Predictor (`captures/src/infer.py`):** Implement preprocessing in pure `Pillow` + `NumPy` (matching `timm` `val_transform`: resize/center-crop to `256x256` and ImageNet normalize) + `onnxruntime` on `best_milestone2.onnx`. Contract: `(H, W, 3) uint8 -> (1, 3, 256, 256) float32 -> probs (6,) float32`, routing predictions with `confidence < 0.70` to `"review"`.
- **Service & Review Queue (`captures/app/`):** Lightweight FastAPI app exposing `GET /health` and `POST /predict` (accepts an uploaded camera frame and returns `{raw_class, routed_bin, confidence, probs}`), saving `"review"`-routed frames to a local review folder for contamination audits.
- **Container (`Dockerfile` + `requirements-edge.txt`):** Minimal `python:3.12-slim` CPU image (no `torch`/`timm`, keeping image size small) built with `docker buildx` for `linux/amd64,linux/arm64` edge devices, bundling `best_milestone2.onnx`, `captures/src/`, and `captures/app/`.
- **Verification:**
  - `pytest`: verify pure-NumPy preprocessing parity against `timm` (`max_abs_diff < 1e-5`), `(H, W, 3) uint8 -> probs (6,) float32` summing to `1.0`, `tau=0.70` `"review"` routing, and FastAPI `TestClient` `/health` + `/predict`.
  - Container check: `docker build` / `docker buildx` (`linux/amd64,linux/arm64`) and smoke-test `/health` + `/predict`.