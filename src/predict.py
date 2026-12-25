"""Inference and disease recommendation module for Baseline CNN and ResNet50."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    DEFAULT_MANIFEST_DIR,
    IMAGE_SIZE,
    load_and_preprocess_image,
    preprocess_pil_image,
)

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "baseline_cnn": {
        "display_name": "Baseline CNN",
        "model_path": Path("models/baseline_cnn_best.keras"),
        "requires_resnet_preprocess": False,
    },
    "resnet50_transfer": {
        "display_name": "ResNet50 Transfer Learning",
        "model_path": Path("models/resnet50_transfer_deploy.keras"),
        "requires_resnet_preprocess": True,
    },
}

_CONDITION_RECOMMENDATIONS: dict[str, dict[str, Any]] = {
    "healthy": {
        "summary": "No visible foliar disease symptoms detected.",
        "management": [
            "Continue routine watering, balanced fertilization, and weed control.",
            "Inspect leaves periodically for early signs of spots, blight, or pests.",
        ],
        "prevention": [
            "Maintain proper plant spacing for airflow and avoid overhead watering late in the day.",
        ],
    },
    "Apple_scab": {
        "summary": "Fungal disease (Venturia inaequalis) causing olive-brown to black scab lesions.",
        "management": [
            "Prune and remove heavily infected leaves or twigs to reduce inoculum.",
            "Apply recommended protective fungicides according to local agricultural extension schedules.",
        ],
        "prevention": [
            "Rake and destroy fallen leaves in autumn and plant scab-resistant apple cultivars.",
        ],
    },
    "Black_rot": {
        "summary": "Fungal infection causing circular brown/black leaf spots, fruit rot, or cankers.",
        "management": [
            "Remove infected leaves, mummified fruit, and dead wood/cankers from the canopy.",
            "Consult local extension guidelines for targeted fungicide sprays during wet periods.",
        ],
        "prevention": [
            "Sanitize pruning tools between cuts and ensure good canopy ventilation.",
        ],
    },
    "Cedar_apple_rust": {
        "summary": "Fungal rust disease producing bright orange-yellow spots on apple foliage.",
        "management": [
            "Remove nearby juniper/cedar galls where feasible and prune severely spotted foliage.",
            "Use protective fungicides early in the spring shoot-growth window if pressure is high.",
        ],
        "prevention": [
            "Select rust-resistant apple varieties and avoid planting near eastern red cedar hosts.",
        ],
    },
    "Powdery_mildew": {
        "summary": "Fungal disease appearing as white powdery patches on leaf surfaces.",
        "management": [
            "Remove severely affected leaves and improve air circulation around plants.",
            "Apply sulfur, potassium bicarbonate, or labeled anti-mildew fungicides as advised.",
        ],
        "prevention": [
            "Avoid excessive nitrogen fertilization and overcrowded plantings.",
        ],
    },
    "Cercospora_leaf_spot Gray_leaf_spot": {
        "summary": "Fungal leaf spot (Cercospora zeae-maydis) forming rectangular tan-gray lesions.",
        "management": [
            "Monitor lower canopy progression toward ear leaves and apply labeled fungicides if threshold is met.",
        ],
        "prevention": [
            "Rotate crops away from continuous corn and manage residue to reduce overwintering spores.",
        ],
    },
    "Common_rust_": {
        "summary": "Fungal rust (Puccinia sorghi) producing cinnamon-brown pustules on leaves.",
        "management": [
            "Evaluate hybrid susceptibility and consider foliar fungicide only when disease pressure threatens yield.",
        ],
        "prevention": [
            "Plant rust-resistant corn hybrids and avoid late planting in high-risk areas.",
        ],
    },
    "Northern_Leaf_Blight": {
        "summary": "Fungal blight (Exserohilum turcicum) causing long cigar-shaped gray-green lesions.",
        "management": [
            "Scout before tasseling and apply recommended fungicides if upper leaves show spreading lesions.",
        ],
        "prevention": [
            "Use resistant hybrids, rotate crops, and manage infected crop residue.",
        ],
    },
    "Esca_(Black_Measles)": {
        "summary": "Grapevine trunk disease complex causing tiger-stripe leaf chlorosis and necrosis.",
        "management": [
            "Prune out dead cordons/wood during dry weather and avoid large pruning wounds.",
        ],
        "prevention": [
            "Protect pruning cuts with approved wound sealants and remove severely declining vines.",
        ],
    },
    "Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "summary": "Fungal grape leaf spot causing irregular dark brown spots and premature defoliation.",
        "management": [
            "Remove heavily blighted foliage and apply vineyard-approved fungicides during humid spells.",
        ],
        "prevention": [
            "Promote canopy airflow through shoot positioning and leaf removal in the fruit zone.",
        ],
    },
    "Haunglongbing_(Citrus_greening)": {
        "summary": "Serious bacterial disease (Candidatus Liberibacter) spread by citrus psyllids, causing blotchy mottling.",
        "management": [
            "Confirm infection via agricultural extension diagnostics and control Asian citrus psyllid vectors.",
            "Remove confirmed infected trees promptly if required by local quarantine/extension guidance.",
        ],
        "prevention": [
            "Use certified disease-free nursery stock and monitor traps for psyllids.",
        ],
    },
    "Bacterial_spot": {
        "summary": "Bacterial infection (Xanthomonas spp.) causing water-soaked dark spots on leaves and fruit.",
        "management": [
            "Remove symptomatic lower leaves and avoid working in wet foliage to prevent spread.",
            "Apply copper-based bactericides as recommended by local extension services.",
        ],
        "prevention": [
            "Use pathogen-free seed/transplants, drip irrigation, and 2–3 year crop rotation.",
        ],
    },
    "Early_blight": {
        "summary": "Fungal disease (Alternaria solani) forming dark concentric target-ring spots on older leaves.",
        "management": [
            "Prune lower infected leaves and mulch soil to limit splash dispersal.",
            "Apply recommended protectant fungicides if humidity remains high.",
        ],
        "prevention": [
            "Rotate out of solanaceous crops and water at the base rather than overhead.",
        ],
    },
    "Late_blight": {
        "summary": "Aggressive oomycete disease (Phytophthora infestans) causing dark water-soaked lesions and white mold.",
        "management": [
            "Isolate or destroy heavily infected plants immediately to prevent rapid spread.",
            "Apply targeted oomycete fungicides promptly under cool, wet conditions.",
        ],
        "prevention": [
            "Plant certified disease-free seed tubers/transplants and eliminate volunteer hosts.",
        ],
    },
    "Leaf_scorch": {
        "summary": "Fungal strawberry disease (Diplocarpon earliana) causing purplish spots that coalesce into scorched margins.",
        "management": [
            "Remove infected older leaves after harvest and improve bed aeration.",
            "Apply labeled fungicides if early-season infection threatens foliage vigor.",
        ],
        "prevention": [
            "Use clean planting stock, drip irrigation, and resistant cultivars.",
        ],
    },
    "Leaf_Mold": {
        "summary": "Fungal tomato disease (Passalora fulva) causing pale yellow upper spots with olive-gray mold beneath.",
        "management": [
            "Reduce greenhouse/tunnel humidity below 85% via venting and remove affected leaves.",
            "Use labeled fungicides when environmental control alone is insufficient.",
        ],
        "prevention": [
            "Select leaf-mold-resistant tomato cultivars and avoid leaf wetness.",
        ],
    },
    "Septoria_leaf_spot": {
        "summary": "Fungal disease (Septoria lycopersici) producing small circular spots with dark borders and gray centers.",
        "management": [
            "Remove lower spotted leaves, sanitize tools, and mulch around plant bases.",
            "Apply protectant fungicides on a regular interval during wet weather.",
        ],
        "prevention": [
            "Rotate crops for 2–3 years and remove solanaceous weeds and debris.",
        ],
    },
    "Spider_mites Two-spotted_spider_mite": {
        "summary": "Arachnid pest feeding causing fine yellow stippling, bronzing, and webbing on leaf undersides.",
        "management": [
            "Wash undersides of leaves with water spray and prune heavily infested foliage.",
            "Use insecticidal soap, horticultural oil, or predatory mites as needed.",
        ],
        "prevention": [
            "Avoid water stress and dusty conditions, and preserve beneficial predatory insects.",
        ],
    },
    "Target_Spot": {
        "summary": "Fungal disease (Corynespora cassiicola) causing zonate brown necrotic spots with yellow halos.",
        "management": [
            "Prune lower leaves for airflow and apply recommended foliar fungicides if spreading.",
        ],
        "prevention": [
            "Avoid prolonged leaf wetness and remove infected crop residue after harvest.",
        ],
    },
    "Tomato_Yellow_Leaf_Curl_Virus": {
        "summary": "Viral disease (TYLCV) transmitted by whiteflies, causing upward leaf curling, yellowing, and stunting.",
        "management": [
            "Rogue out severely infected plants early and manage whitefly vectors using sticky traps or approved controls.",
        ],
        "prevention": [
            "Plant TYLCV-resistant varieties and use insect-proof netting on nurseries.",
        ],
    },
    "Tomato_mosaic_virus": {
        "summary": "Stable tobamovirus causing light/dark green mosaic mottling and leaf distortion.",
        "management": [
            "Remove infected plants carefully and wash hands/tools thoroughly with soap or disinfectant.",
        ],
        "prevention": [
            "Use certified virus-free seed, resistant cultivars, and strict tool sanitation.",
        ],
    },
}


def load_class_names(manifest_dir: str | Path = DEFAULT_MANIFEST_DIR) -> list[str]:
    """Load ordered 38 class names from class_mapping.json."""
    mapping_path = Path(manifest_dir) / "class_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Class mapping not found: '{mapping_path}'")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    num_classes = int(mapping["num_classes"])
    return [mapping["idx_to_class"][str(i)] for i in range(num_classes)]


def format_class_label(class_name: str) -> dict[str, Any]:
    """Split a PlantVillage class label into crop, condition, and readable display name."""
    parts = class_name.split("___", maxsplit=1)
    raw_crop = parts[0]
    raw_condition = parts[1] if len(parts) > 1 else "unknown"
    crop = raw_crop.replace(",_", ", ").replace("_", " ").strip()
    condition = raw_condition.replace("_", " ").strip()
    is_healthy = raw_condition.lower() == "healthy"
    return {
        "class_name": class_name,
        "crop": crop,
        "condition": condition,
        "raw_condition": raw_condition,
        "is_healthy": is_healthy,
        "display_name": f"{crop} — {condition}",
    }


def get_disease_recommendation(class_name: str) -> dict[str, Any]:
    """Return structured disease management and prevention guidance for any class label."""
    info = format_class_label(class_name)
    raw_cond = info["raw_condition"]
    rec = _CONDITION_RECOMMENDATIONS.get(raw_cond)
    if rec is None:
        rec = {
            "summary": f"Detected condition '{info['condition']}' on {info['crop']}.",
            "management": [
                "Inspect affected foliage closely and consult local agricultural extension advice for targeted treatment.",
            ],
            "prevention": [
                "Maintain field sanitation, crop rotation, and good air circulation.",
            ],
        }
    return {
        **info,
        "summary": rec["summary"],
        "management": list(rec["management"]),
        "prevention": list(rec["prevention"]),
    }


def preprocess_for_model(
    image: Image.Image | str | Path,
    model_type: str,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb_01, model_input_batch) matching the selected model architecture."""
    if model_type not in MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Expected one of {list(MODEL_CONFIGS)}."
        )

    if isinstance(image, (str, Path)):
        rgb_01 = load_and_preprocess_image(image, image_size=image_size)
    elif isinstance(image, Image.Image):
        rgb_01 = preprocess_pil_image(image, image_size=image_size)
    else:
        raise TypeError(f"Expected PIL.Image.Image or file path, got {type(image).__name__}")

    batch = np.expand_dims(rgb_01, axis=0).astype(np.float32)
    if MODEL_CONFIGS[model_type]["requires_resnet_preprocess"]:
        batch = tf.keras.applications.resnet50.preprocess_input(batch * 255.0)
    return rgb_01, batch


def load_prediction_model(
    model_type: str,
    model_path: str | Path | None = None,
) -> tf.keras.Model:
    """Load a trained Keras checkpoint for the requested model type."""
    if model_type not in MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Expected one of {list(MODEL_CONFIGS)}."
        )
    resolved = Path(model_path or MODEL_CONFIGS[model_type]["model_path"])
    if not resolved.is_file():
        raise FileNotFoundError(f"Trained model file not found: '{resolved}'")
    return tf.keras.models.load_model(resolved, compile=False)


def predict_image(
    model: tf.keras.Model,
    image: Image.Image | str | Path,
    class_names: list[str],
    model_type: str,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run real inference on a leaf image and return top-k predictions and guidance."""
    rgb_01, model_input = preprocess_for_model(image=image, model_type=model_type)
    probs = np.asarray(model.predict(model_input, verbose=0)[0], dtype=np.float32)
    if probs.shape[0] != len(class_names):
        raise ValueError(
            f"Model output dimension {probs.shape[0]} does not match {len(class_names)} class names."
        )

    k = max(1, min(top_k, len(class_names)))
    top_indices = np.argsort(probs)[::-1][:k]
    pred_idx = int(top_indices[0])
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    top_predictions = []
    for idx in top_indices:
        cname = class_names[int(idx)]
        formatted = format_class_label(cname)
        top_predictions.append(
            {
                "index": int(idx),
                "class_name": cname,
                "display_name": formatted["display_name"],
                "probability": float(probs[int(idx)]),
            }
        )

    return {
        "model_type": model_type,
        "model_display_name": MODEL_CONFIGS[model_type]["display_name"],
        "predicted_index": pred_idx,
        "predicted_class": pred_class,
        "confidence": confidence,
        "top_k": top_predictions,
        "recommendation": get_disease_recommendation(pred_class),
        "rgb_01": rgb_01,
        "model_input": model_input,
    }
