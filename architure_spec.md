# Smart-Bin Model Architecture (Simple Guide)

This document explains how the waste-sorting model works from end to end, in plain language.

---

## 1. The Big Picture

You give the system a photo of a single piece of trash. It figures out which of **6 categories** the item belongs to:

- `cardboard`
- `glass`
- `metal`
- `paper`
- `plastic`
- `trash`

If the model is **confident enough**, it sends the item to that bin. If it is **unsure**, it sends the item to `"review"` instead of risking contaminating a recycling bin.

```mermaid
flowchart LR
    A["Camera Photo\n(H, W, 3) uint8"] --> B["Clean & Resize\n(1, 3, 256, 256) float32"]
    B --> C["MobileNetV4 Backbone\n(Pretrained Vision Brain)"]
    C --> D["6-Class Head\n(6 raw scores / logits)"]
    D --> E["Softmax\n(6 probabilities, sum = 1.0)"]
    E --> F{"Highest score >= 0.70?"}
    F -- "Yes" --> G["Route to predicted bin\n(e.g. plastic, paper, ...)"]
    F -- "No" --> H["Route to 'review'\n& save photo for audit"]
```

---

## 2. Step-by-Step Walkthrough

### Step 1: Prepare the Image (Preprocessing)
Before the model can look at a photo, the image is standardized into the exact format the model expects (implemented in pure `Pillow` + `NumPy` in `captures/src/infer.py`):

1. **Resize** the shorter side using bicubic interpolation (`img_size / 0.95 ≈ 269 px`).
2. **Center-crop** to a `256 × 256` square.
3. **Scale pixel values** from `0–255` to `0.0–1.0`.
4. **Normalize** using standard ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]` so colors match what the pretrained model saw during training.
5. **Reorder dimensions** from `(height, width, channels)` to `(batch, channels, height, width)`.

- **Shape contract:** `(H, W, 3) uint8 -> (1, 3, 256, 256) float32`

### Step 2: Feature Extractor (`MobileNetV4-Conv-Medium`)
The core model is **`timm/mobilenetv4_conv_medium.e500_r256_in1k`**:

- **What it is:** A lightweight, mobile-friendly convolutional neural network (CNN) originally pretrained on **ImageNet** (1,000 everyday object categories).
- **Why it is used:** Instead of learning how to see edges, textures, shininess, and shapes from scratch, it starts with strong visual knowledge and only needs to be fine-tuned for the 6 waste categories.
- **Why "Conv-Medium":** It uses fast convolution blocks designed to run efficiently on everyday CPUs and edge devices (no GPU required at inference time).

### Step 3: Classification Head (6 Outputs)
The original 1,000-class ImageNet output layer is replaced with a **6-class linear head** (`num_classes=6`), one output per waste category.

- The model outputs **6 raw scores (logits)**: one number per class.
- **Shape contract:** `(B, 3, 256, 256) float32 -> (B, 6) float32`

### Step 4: Turn Scores into Probabilities (`Softmax`)
A numerically stable `softmax` converts the 6 raw scores into probabilities between `0` and `1` that add up to `1.0`.

- **Shape contract:** `logits (6,) float32 -> probs (6,) float32`
- The highest probability is the model's **confidence**, and its index is the **`raw_class`**.

### Step 5: Confidence-Based Routing (Safety Gate)
Not every prediction should go straight into a recycling bin—one wrong item can contaminate a whole batch.

- Threshold: **`tau = 0.70`** (chosen from the purity vs. coverage sweep on the validation split in Milestone 3).
- If `confidence >= 0.70` → `routed_bin = raw_class`.
- If `confidence < 0.70` → `routed_bin = "review"`, and the FastAPI service saves the frame as a JPEG into `review_queue/` for later inspection and retraining.

---

## 3. How the Model Is Trained (Milestones 1–2)

| Component | Choice | Plain-Language Reason |
| :--- | :--- | :--- |
| **Data Split** | Stratified 80/20 (`SEED=42`) | Keeps the same class proportions in train and validation for fair comparisons across milestones. |
| **Loss Function** | Weighted `CrossEntropyLoss` | Measures how wrong the predictions are. Class weights `(6,) float32` (from the training split only) give extra importance to rare classes like `trash` (137 images) vs. common ones like `paper` (594 images). |
| **Optimizer** | `AdamW` | Adjusts model weights smoothly while gently discouraging overfitting. |
| **LR Schedule** | `CosineAnnealingLR` (`eta_min=1e-6`) | Gradually lowers the learning rate over 15–20 epochs so the model settles cleanly instead of overshooting. |
| **Checkpointing** | Best validation accuracy (or macro-F1), optional early stopping (`patience=5`) | Keeps the strongest version of the model seen during training. |

*(Milestone 1 baseline reached **79.25%** validation accuracy before adding class weighting and cosine scheduling in Milestone 2.)*

---

## 4. How It Runs in Production (Milestones 3–4)

Training happens with **PyTorch + `timm`**, but the deployed edge app **does not include PyTorch or `timm` at all**:

1. **Export to ONNX:** The best Milestone 2 checkpoint is exported to `best_milestone2.onnx` (`opset_version=17`, dynamic batch axis), verified against PyTorch logits (`max_abs_diff < 1e-4`).
2. **CPU Runtime:** `captures/src/infer.py` loads `best_milestone2.onnx` using `onnxruntime` (`CPUExecutionProvider`) with pure `Pillow` + `NumPy` preprocessing.
3. **Web API:** `captures/app/main.py` wraps the predictor in a lightweight FastAPI service:
   - `GET /health` — reports service status, whether the model is loaded, and the active `tau`.
   - `POST /predict` — accepts an uploaded image and returns `{raw_class, routed_bin, confidence, probs}`.
4. **Edge Container:** Packaged in a minimal `python:3.12-slim` Docker image targeting `linux/amd64` and `linux/arm64` edge devices.

---

## 5. Quick Shape Reference

| Stage | Input Shape & Dtype | Output Shape & Dtype |
| :--- | :--- | :--- |
| Raw camera frame | — | `(H, W, 3) uint8` |
| `preprocess_frame()` | `(H, W, 3) uint8` | `(1, 3, 256, 256) float32` |
| ONNX model (`"images"` → `"logits"`) | `(B, 3, 256, 256) float32` | `(B, 6) float32` |
| `softmax()` | `(6,) float32` | `(6,) float32` (sums to `1.0`) |
| Routing decision | `probs (6,) float32`, `tau = 0.70` | `{raw_class, routed_bin, confidence, probs}` |
