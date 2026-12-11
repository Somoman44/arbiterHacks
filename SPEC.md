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