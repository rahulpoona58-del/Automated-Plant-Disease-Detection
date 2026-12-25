"""Grad-CAM visualization module for model interpretability (Baseline CNN and ResNet50)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_CONV_LAYERS: dict[str, str] = {
    "baseline_cnn": "conv_block_4_relu",
    "resnet50_transfer": "conv5_block3_out",
}


def _find_nested_backbone(model: tf.keras.Model) -> tuple[int, tf.keras.Model] | None:
    """Return (layer_index, submodel) if the model wraps a backbone sub-model."""
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            return idx, layer
    return None


def resolve_target_layer(
    model: tf.keras.Model,
    model_type: str | None = None,
    layer_name: str | None = None,
) -> tuple[bool, str]:
    """Resolve whether target layer is inside a nested backbone and return its name."""
    nested = _find_nested_backbone(model)
    if layer_name is not None:
        if nested is not None:
            _, submodel = nested
            try:
                submodel.get_layer(layer_name)
                return True, layer_name
            except ValueError:
                pass
        model.get_layer(layer_name)
        return False, layer_name

    if model_type in DEFAULT_CONV_LAYERS:
        candidate = DEFAULT_CONV_LAYERS[model_type]
        if nested is not None:
            _, submodel = nested
            try:
                submodel.get_layer(candidate)
                return True, candidate
            except ValueError:
                pass
        try:
            model.get_layer(candidate)
            return False, candidate
        except ValueError:
            pass

    if nested is not None:
        _, submodel = nested
        return True, submodel.layers[-1].name

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return False, layer.name
    raise ValueError(f"Could not locate a convolutional target layer in model '{model.name}'.")


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    model_input: np.ndarray,
    class_idx: int | None = None,
    model_type: str | None = None,
    layer_name: str | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute a normalized [0, 1] Grad-CAM heatmap for a single preprocessed input."""
    arr = np.asarray(model_input, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.expand_dims(arr, axis=0)
    if arr.ndim != 4 or arr.shape[0] != 1:
        raise ValueError(f"Expected single image batch (1, H, W, 3), got {arr.shape}")

    input_tensor = tf.convert_to_tensor(arr, dtype=tf.float32)
    in_nested_backbone, target_name = resolve_target_layer(
        model, model_type=model_type, layer_name=layer_name
    )

    nested = _find_nested_backbone(model)
    if in_nested_backbone and nested is not None:
        backbone_idx, backbone_model = nested
        if target_name == backbone_model.layers[-1].name:
            head_layers = model.layers[backbone_idx + 1 :]
            with tf.GradientTape() as tape:
                conv_outputs = backbone_model(input_tensor, training=False)
                tape.watch(conv_outputs)
                x = conv_outputs
                for layer in head_layers:
                    x = layer(x, training=False)
                preds = x
                target_idx = (
                    int(tf.argmax(preds[0])) if class_idx is None else int(class_idx)
                )
                target_score = preds[:, target_idx]
            grads = tape.gradient(target_score, conv_outputs)
        else:
            # Build sub-graph inside backbone up to target_name, then head from target
            target_tensor = backbone_model.get_layer(target_name).output
            prefix_model = tf.keras.Model(
                inputs=backbone_model.inputs, outputs=target_tensor
            )
            target_idx_in_backbone = next(
                i for i, l in enumerate(backbone_model.layers) if l.name == target_name
            )
            suffix_input = tf.keras.Input(shape=target_tensor.shape[1:])
            sx = suffix_input
            for l in backbone_model.layers[target_idx_in_backbone + 1 :]:
                if isinstance(l, tf.keras.layers.Add):
                    raise ValueError(
                        f"Layer '{target_name}' sits inside a residual branch before '{l.name}'. "
                        f"Use '{backbone_model.layers[-1].name}' for ResNet50 Grad-CAM."
                    )
                sx = l(sx)
            for l in model.layers[backbone_idx + 1 :]:
                sx = l(sx, training=False)
            suffix_model = tf.keras.Model(inputs=suffix_input, outputs=sx)

            with tf.GradientTape() as tape:
                conv_outputs = prefix_model(input_tensor, training=False)
                tape.watch(conv_outputs)
                preds = suffix_model(conv_outputs, training=False)
                target_idx = (
                    int(tf.argmax(preds[0])) if class_idx is None else int(class_idx)
                )
                target_score = preds[:, target_idx]
            grads = tape.gradient(target_score, conv_outputs)
    else:
        model_inputs = model.inputs[0] if len(model.inputs) == 1 else model.inputs
        grad_model = tf.keras.Model(
            inputs=model_inputs,
            outputs=[model.get_layer(target_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(input_tensor, training=False)
            target_idx = (
                int(tf.argmax(preds[0])) if class_idx is None else int(class_idx)
            )
            target_score = preds[:, target_idx]
        grads = tape.gradient(target_score, conv_outputs)

    if grads is None:
        raise RuntimeError(
            f"Grad-CAM gradients are None for target layer '{target_name}'."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = float(tf.reduce_max(heatmap))
    if max_val > 0.0:
        heatmap = heatmap / max_val

    confidence = float(preds[0, target_idx])
    return heatmap.numpy().astype(np.float32), target_idx, confidence


def overlay_gradcam_on_image(
    rgb_image_01: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Resize Grad-CAM heatmap to image dimensions and blend over [0, 1] RGB image."""
    img = np.asarray(rgb_image_01, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {img.shape}")

    base_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    h, w = base_uint8.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"Image dimensions must be positive, got {(h, w)}")

    hm = np.nan_to_num(np.asarray(heatmap, dtype=np.float32), nan=0.0)
    hm = np.clip(hm, 0.0, 1.0)
    hm_resized = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_uint8 = np.uint8(255 * hm_resized)

    colored_bgr = cv2.applyColorMap(hm_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base_uint8, 1.0 - alpha, colored_rgb, alpha, 0)
    return blended
