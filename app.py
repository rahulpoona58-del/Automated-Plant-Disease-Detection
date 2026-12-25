"""Streamlit web application for Automated Plant Disease Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.gradcam import compute_gradcam_heatmap, overlay_gradcam_on_image
from src.predict import (
    MODEL_CONFIGS,
    load_class_names,
    load_prediction_model,
    predict_image,
)

EVAL_COMPARISON_PATH = Path("outputs/evaluation/model_comparison.json")
DEFAULT_MODEL_TYPE = "resnet50_transfer"


st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
)


def _apply_agriculture_theme() -> None:
    """Apply a simple natural-green agriculture theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f4f9f4;
        }
        h1, h2, h3 {
            color: #1b4332;
        }
        .result-card {
            background-color: #ffffff;
            border-left: 5px solid #2d6a4f;
            border-radius: 6px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def select_best_model_type() -> str:
    """Return the best verified model key from evaluation results, defaulting to ResNet50."""
    if EVAL_COMPARISON_PATH.is_file():
        try:
            rows = json.loads(EVAL_COMPARISON_PATH.read_text(encoding="utf-8"))
            if isinstance(rows, list) and rows:
                best = max(rows, key=lambda r: float(r.get("accuracy", 0.0)))
                mtype = best.get("model_type")
                if mtype in MODEL_CONFIGS and Path(MODEL_CONFIGS[mtype]["model_path"]).is_file():
                    return str(mtype)
        except Exception:
            pass
    return DEFAULT_MODEL_TYPE


@st.cache_resource(show_spinner="Loading trained model...")
def get_cached_model(model_type: str) -> Any:
    """Load and cache the trained Keras model once per session."""
    return load_prediction_model(model_type=model_type)


@st.cache_data
def get_cached_class_names() -> list[str]:
    """Load and cache the 38-class PlantVillage label list."""
    return load_class_names()


def main() -> None:
    _apply_agriculture_theme()

    st.title("Automated Plant Disease Detection")
    st.write(
        "Upload a plant leaf image (JPG, JPEG, or PNG) to identify the leaf condition, "
        "inspect the Grad-CAM attention heatmap, and view basic disease management guidance."
    )

    model_type = select_best_model_type()
    model_info = MODEL_CONFIGS[model_type]
    model_path = Path(model_info["model_path"])

    if not model_path.is_file():
        st.error(
            f"Trained model file not found at `{model_path.as_posix()}`. "
            "Please ensure the model checkpoint is available before running predictions."
        )
        st.stop()

    try:
        class_names = get_cached_class_names()
    except FileNotFoundError as exc:
        st.error(f"Class mapping file is missing: {exc}")
        st.stop()

    try:
        model = get_cached_model(model_type)
    except Exception as exc:
        st.error(f"Failed to load trained model from `{model_path.as_posix()}`: {exc}")
        st.stop()

    st.caption(f"Active Model: **{model_info['display_name']}** (`{model_path.name}`)")

    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )

    if uploaded_file is None:
        st.info("Please upload a plant leaf image to get a prediction.")
        return

    try:
        pil_image = Image.open(uploaded_file)
        pil_image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Invalid or unreadable image file: {exc}")
        return

    with st.spinner("Analyzing leaf image and generating Grad-CAM..."):
        try:
            result = predict_image(
                model=model,
                image=pil_image,
                class_names=class_names,
                model_type=model_type,
                top_k=3,
            )
            heatmap, _, _ = compute_gradcam_heatmap(
                model=model,
                model_input=result["model_input"],
                class_idx=result["predicted_index"],
                model_type=model_type,
            )
            gradcam_overlay = overlay_gradcam_on_image(result["rgb_01"], heatmap)
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")
            return

    rec = result["recommendation"]
    confidence_pct = result["confidence"] * 100.0

    col_img, col_cam = st.columns(2)
    with col_img:
        st.subheader("Uploaded Leaf Image")
        st.image(pil_image, use_container_width=True)
    with col_cam:
        st.subheader("Grad-CAM Heatmap")
        st.image(gradcam_overlay, use_container_width=True)

    st.subheader("Prediction Result")
    st.markdown(
        f"""
        <div class="result-card">
            <strong>Condition:</strong> {rec['display_name']}<br>
            <strong>Confidence:</strong> {confidence_pct:.2f}%<br>
            <strong>Status:</strong> {"Healthy" if rec["is_healthy"] else "Disease / Pest Detected"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Disease Recommendation")
    st.write(rec["summary"])
    st.markdown("**Management Steps:**")
    for item in rec["management"]:
        st.markdown(f"- {item}")
    st.markdown("**Prevention:**")
    for item in rec["prevention"]:
        st.markdown(f"- {item}")


if __name__ == "__main__":
    main()
