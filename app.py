"""Streamlit web application for Automated Plant Disease Detection."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.gradcam import compute_gradcam_heatmap, overlay_gradcam_on_image
from src.predict import (
    MODEL_CONFIGS,
    load_class_names,
    load_prediction_model,
    predict_image,
)

EVAL_COMPARISON_PATH = Path("outputs/evaluation/model_comparison.json")
DEFAULT_MODEL_TYPE = "resnet50_transfer"
MAX_DISPLAY_SIZE = (768, 768)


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


def _prepare_rgb_image(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and normalize any image mode (RGBA/L/P/CMYK) to RGB."""
    oriented = ImageOps.exif_transpose(image)
    return oriented.convert("RGB")


def _make_display_image(rgb_image: Image.Image) -> Image.Image:
    """Create a memory-safe RGB preview copy preserving the original aspect ratio."""
    preview = rgb_image.copy()
    preview.thumbnail(MAX_DISPLAY_SIZE, Image.Resampling.BILINEAR)
    return preview


def _pil_to_data_uri(image: Image.Image) -> str:
    """Encode an RGB PIL image as an inline PNG data URI for reliable st.image rendering."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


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
        help="Supported formats: JPG, JPEG, PNG (up to 20 MB)",
    )

    if uploaded_file is None:
        st.info("Please upload a plant leaf image to get a prediction.")
        return

    try:
        raw_image = Image.open(uploaded_file)
        raw_image.load()
        rgb_image = _prepare_rgb_image(raw_image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Invalid or unreadable image file: {exc}")
        return

    display_image = _make_display_image(rgb_image)

    with st.spinner("Analyzing leaf image..."):
        try:
            result = predict_image(
                model=model,
                image=rgb_image,
                class_names=class_names,
                model_type=model_type,
                top_k=3,
            )
        except Exception as exc:
            st.error(f"Could not predict disease for this image: {exc}")
            return

    gradcam_image: Image.Image | None = None
    gradcam_error: str | None = None
    with st.spinner("Generating Grad-CAM heatmap..."):
        try:
            heatmap, _, _ = compute_gradcam_heatmap(
                model=model,
                model_input=result["model_input"],
                class_idx=result["predicted_index"],
                model_type=model_type,
            )
            display_rgb_01 = np.asarray(display_image, dtype=np.float32) / 255.0
            gradcam_overlay = overlay_gradcam_on_image(display_rgb_01, heatmap)
            gradcam_image = Image.fromarray(gradcam_overlay)
        except Exception as exc:
            gradcam_error = str(exc)

    rec = result["recommendation"]
    confidence_pct = result["confidence"] * 100.0

    col_img, col_cam = st.columns(2)
    with col_img:
        st.subheader("Uploaded Leaf Image")
        st.image(_pil_to_data_uri(display_image), width="stretch")
    with col_cam:
        st.subheader("Grad-CAM Heatmap")
        if gradcam_image is not None:
            st.image(_pil_to_data_uri(gradcam_image), width="stretch")
        else:
            st.warning(f"Grad-CAM heatmap could not be generated: {gradcam_error}")

    st.subheader("Prediction Result")
    safe_name = html.escape(str(rec["display_name"]))
    status_label = "Healthy" if rec["is_healthy"] else "Disease / Pest Detected"
    st.markdown(
        f"""
        <div class="result-card">
            <strong>Condition:</strong> {safe_name}<br>
            <strong>Confidence:</strong> {confidence_pct:.2f}%<br>
            <strong>Status:</strong> {status_label}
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
