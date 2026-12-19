"""Streamlit showcase app for the Edge-Ready Smart-Bin Classifier."""

from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image
import streamlit as st

from captures.src.infer import SmartBinPredictor

DOCKER_IMAGE = "somo44/smart-bin:1.0"
DEFAULT_VIDEO_CANDIDATES = (
    Path("assets/smart-bin.gif"),
    Path("assets/demo.mp4"),
    Path("assets/demo.webm"),
)
COLAB_DIR = Path("Colab")
ONNX_MODEL_PATH = COLAB_DIR / "milestone3" / "best_milestone2.onnx"
DEFAULT_TAU = 0.70

ARTIFACT_SPECS: dict[str, tuple[str, str]] = {
    "m1_cm": ("Milestone 1 — Confusion Matrix", "milestone1/confusion_matrix.png"),
    "m1_grid": ("Milestone 1 — Sample Predictions", "milestone1/pred_grid.png"),
    "m2_curves": ("Milestone 2 — Training Curves & LR", "milestone2/training_curves_m2.png"),
    "m2_cm": ("Milestone 2 — Confusion Matrix", "milestone2/confusion_matrix_m2.png"),
    "m3_purity": ("Milestone 3 — Purity vs. Coverage", "milestone3/purity_coverage_m3.png"),
}


def load_milestone_artifacts(colab_dir: Path) -> Dict[str, tuple[str, Path]]:
    """Collect existing training/evaluation plot paths from Colab/ keyed by artifact ID."""
    artifacts: Dict[str, tuple[str, Path]] = {}
    for key, (label, rel_path) in ARTIFACT_SPECS.items():
        full_path = colab_dir / rel_path
        if full_path.exists():
            artifacts[key] = (label, full_path)
    return artifacts


@st.cache_resource
def get_predictor(model_path: str, tau: float) -> SmartBinPredictor:
    """Load and cache the ONNX edge predictor across Streamlit reruns."""
    return SmartBinPredictor(Path(model_path), tau=tau)


def _render_image_pair(
    artifacts: Dict[str, tuple[str, Path]],
    keys: tuple[str, ...],
) -> None:
    """Render one or two evaluation plots side by side when present."""
    present = [artifacts[k] for k in keys if k in artifacts]
    if not present:
        st.info("Plots for this milestone were not found under `Colab/`.")
        return
    cols = st.columns(len(present))
    for col, (label, img_path) in zip(cols, present):
        with col:
            st.caption(label)
            st.image(str(img_path), use_container_width=True)


def render_hero_and_docker(docker_image: str) -> None:
    """Display copyable Docker Hub pull/run commands and endpoint examples."""
    st.subheader("Run with Docker")
    col1, col2 = st.columns(2)
    with col1:
        st.caption("1. Pull the image from Docker Hub")
        st.code(f"docker pull {docker_image}", language="bash")
    with col2:
        st.caption("2. Start the FastAPI inference server")
        st.code(f"docker run --rm -p 8000:8000 {docker_image}", language="bash")

    with st.expander("Test endpoints (`GET /health`, `POST /predict`)"):
        st.code(
            "curl http://localhost:8000/health\n"
            "curl -X POST -F \"file=@sample.jpg\" http://localhost:8000/predict",
            language="bash",
        )


def render_demo_video(video_candidates: tuple[Path, ...]) -> None:
    """Embed the recorded demo GIF/video or show a drop-in placeholder if missing."""
    st.subheader("Quick Demo")
    existing_demo = next((p for p in video_candidates if p.exists()), None)
    if existing_demo is not None:
        if existing_demo.suffix.lower() == ".gif":
            st.image(str(existing_demo), use_container_width=True)
        else:
            st.video(str(existing_demo))
        return

    with st.container(border=True):
        st.info(
            "Demo placeholder — drop your recording at `assets/smart-bin.gif`, "
            "`assets/demo.mp4`, or `assets/demo.webm` and refresh this page to embed it here."
        )


def render_stats_and_milestones(artifacts: Dict[str, tuple[str, Path]]) -> None:
    """Show headline metrics and per-milestone tabs with evaluation plots."""
    st.subheader("Model & Edge Stats")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("M1 Val Acc (Baseline)", "79.25%")
    c2.metric("M2 Peak Val Acc", "~88.6%", "+9.4% vs. M1")
    c3.metric("Confidence Threshold (τ)", f"{DEFAULT_TAU:.2f}", "routes < τ to review")
    c4.metric("ONNX Model Size", "33.7 MB", "No PyTorch/timm")

    st.markdown("#### Milestones")
    m1_tab, m2_tab, m3_tab, m4_tab = st.tabs([
        "M1: Baseline",
        "M2: Stabilized & Imbalance-Aware",
        "M3: Confidence & ONNX",
        "M4: Edge Container",
    ])

    with m1_tab:
        st.markdown(
            "- **Backbone:** `timm/mobilenetv4_conv_medium.e500_r256_in1k` (`num_classes=6`)\n"
            "- **Setup:** Stratified 80/20 split (`SEED=42`), `AdamW` + `CrossEntropyLoss`\n"
            "- **Result:** `79.25%` validation accuracy (Epoch 4)"
        )
        _render_image_pair(artifacts, ("m1_cm", "m1_grid"))

    with m2_tab:
        st.markdown(
            "- **Stabilization:** `CosineAnnealingLR` (`eta_min=1e-6`) over 15 epochs\n"
            "- **Class Imbalance:** Training-split inverse-sqrt class weights (`trash: 137` vs. `paper: 594`)\n"
            "- **Result:** Peak validation accuracy `~88.6%` at Epoch 10 (see curve)"
        )
        _render_image_pair(artifacts, ("m2_curves", "m2_cm"))

    with m3_tab:
        st.markdown(
            "- **Purity vs. Coverage:** Swept confidence threshold `τ ∈ [0.50, 0.95]` to prevent recyclable bin contamination\n"
            "- **Routing:** Frames with `max(probs) < 0.70` route to `\"review\"`\n"
            "- **ONNX Export:** `opset_version=17`, dynamic batch axis, PyTorch vs. ONNX `max_abs_diff = 1.49e-06`"
        )
        _render_image_pair(artifacts, ("m3_purity",))

    with m4_tab:
        st.markdown(
            "- **Zero-PyTorch Edge Inference:** Pure `Pillow` + `NumPy` preprocessing + `onnxruntime`\n"
            "- **Service:** FastAPI `GET /health` & `POST /predict`, persisting `< τ` frames to `review_queue/`\n"
            f"- **Container:** `python:3.12-slim` image published as `{DOCKER_IMAGE}`"
        )


def render_live_classifier(model_path: Path, tau: float) -> None:
    """Interactive page: upload an image and run SmartBinPredictor."""
    st.subheader("Try It Live (ONNX Edge Predictor)")
    if not model_path.exists():
        st.warning(f"ONNX model not found at `{model_path}`.")
        return

    uploaded = st.file_uploader(
        "Upload a waste item image to test confidence routing",
        type=["jpg", "jpeg", "png", "webp"],
    )
    if uploaded is None:
        return

    with Image.open(uploaded) as img:
        image_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)  # (H, W, 3) uint8

    predictor = get_predictor(str(model_path), tau=tau)
    # (H, W, 3) uint8 -> (1, 3, 256, 256) float32 -> probs (6,) float32
    result = predictor.predict(image_rgb)

    raw_class = str(result["raw_class"])
    routed_bin = str(result["routed_bin"])
    confidence = float(result["confidence"])
    probs = result["probs"]  # (6,) float32

    img_col, res_col = st.columns([1, 2])
    with img_col:
        st.image(image_rgb, caption="Uploaded frame", use_container_width=True)
    with res_col:
        m1, m2, m3 = st.columns(3)
        m1.metric("Raw Class", raw_class)
        m2.metric("Routed Bin", routed_bin)
        m3.metric("Confidence", f"{confidence:.2%}")

        if routed_bin == "review":
            st.warning(
                f"Confidence ({confidence:.2%}) is below τ = {tau:.2f}; "
                "frame routed to `review` to prevent bin contamination."
            )
        else:
            st.success(f"Accepted into `{routed_bin}` bin.")

        prob_map = {
            name: float(p) for name, p in zip(predictor.class_names, probs)
        }
        st.bar_chart(prob_map)


def page_deploy_and_demo() -> None:
    """Page 1: Project overview, Docker Hub commands, and demo video."""
    st.title("Smart-Bin Edge Classifier")
    st.markdown(
        "Containerized waste-sorting classifier (`cardboard`, `glass`, `metal`, `paper`, "
        "`plastic`, `trash`) powered by **MobileNetV4-Conv-Medium** exported to **ONNX** "
        "with zero-PyTorch CPU inference and confidence-based contamination routing."
    )
    render_hero_and_docker(DOCKER_IMAGE)
    st.divider()
    render_demo_video(DEFAULT_VIDEO_CANDIDATES)


def page_milestones_and_stats() -> None:
    """Page 2: Headline stats and per-milestone evaluation tabs."""
    st.title("Milestones & Stats")
    render_stats_and_milestones(load_milestone_artifacts(COLAB_DIR))


def page_try_it_live() -> None:
    """Page 3: Interactive ONNX inference demo."""
    st.title("Try It Live")
    render_live_classifier(ONNX_MODEL_PATH, DEFAULT_TAU)


def main() -> None:
    """Entry point with multi-page navigation."""
    st.set_page_config(
        page_title="Smart-Bin Edge Classifier",
        page_icon="♻️",
        layout="wide",
    )

    nav = st.navigation([
        st.Page(page_deploy_and_demo, title="Deploy & Demo", icon="🐳", default=True),
        st.Page(page_milestones_and_stats, title="Milestones & Stats", icon="📊"),
        st.Page(page_try_it_live, title="Try It Live", icon="🧪"),
    ])
    nav.run()


if __name__ == "__main__":
    main()
