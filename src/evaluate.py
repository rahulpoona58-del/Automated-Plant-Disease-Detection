"""Model evaluation script (accuracy, precision, recall, F1-score, confusion matrix, classification report)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    BATCH_SIZE,
    DEFAULT_MANIFEST_DIR,
    RANDOM_SEED,
    create_tf_dataset,
    load_manifests,
)
from src.train_transfer import create_resnet50_dataset

DEFAULT_OUTPUT_DIR = Path("outputs/evaluation")

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "baseline_cnn": {
        "display_name": "Baseline CNN",
        "default_model_path": Path("models/baseline_cnn_best.keras"),
        "requires_resnet_preprocess": False,
    },
    "resnet50_transfer": {
        "display_name": "ResNet50 Transfer Learning",
        "default_model_path": Path("models/resnet50_transfer_best.keras"),
        "requires_resnet_preprocess": True,
    },
}


def build_test_dataset_for_model(
    test_df: pd.DataFrame,
    model_type: str,
    batch_size: int = BATCH_SIZE,
) -> tf.data.Dataset:
    """Create a deterministic, unaugmented test tf.data.Dataset matching model preprocessing."""
    if model_type not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Expected one of {list(MODEL_SPECS)}."
        )
    if MODEL_SPECS[model_type]["requires_resnet_preprocess"]:
        return create_resnet50_dataset(
            test_df, batch_size=batch_size, shuffle=False, augment=False, seed=RANDOM_SEED
        )
    return create_tf_dataset(
        test_df, batch_size=batch_size, shuffle=False, augment=False, seed=RANDOM_SEED
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted precision/recall/F1, report, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true.shape} and y_pred {y_pred.shape}"
        )

    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "num_samples": int(len(y_true)),
        "num_classes": len(class_names),
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Save a normalized confusion matrix heatmap PNG for 38 classes."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        cm_norm,
        ax=ax,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Row-Normalized Proportion"},
    )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def evaluate_saved_model(
    model_type: str,
    model_path: str | Path | None = None,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """Evaluate a saved Baseline CNN or ResNet50 model on the official test manifest."""
    if model_type not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Expected one of {list(MODEL_SPECS)}."
        )

    spec = MODEL_SPECS[model_type]
    resolved_model_path = Path(model_path or spec["default_model_path"])
    if not resolved_model_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found for '{model_type}': '{resolved_model_path}'"
        )

    _, _, test_df, class_mapping, _ = load_manifests(manifest_dir)
    num_classes = int(class_mapping["num_classes"])
    class_names = [
        class_mapping["idx_to_class"][str(i)] for i in range(num_classes)
    ]

    test_ds = build_test_dataset_for_model(
        test_df=test_df, model_type=model_type, batch_size=batch_size
    )

    model = tf.keras.models.load_model(resolved_model_path)
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_df["label"].to_numpy(dtype=np.int64)

    metrics = compute_classification_metrics(
        y_true=y_true, y_pred=y_pred, class_names=class_names
    )
    metrics["model_type"] = model_type
    metrics["display_name"] = spec["display_name"]
    metrics["model_path"] = str(resolved_model_path.as_posix())
    metrics["requires_resnet_preprocess"] = spec["requires_resnet_preprocess"]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    (out_path / f"{model_type}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (out_path / f"{model_type}_classification_report.txt").write_text(
        metrics["classification_report_text"], encoding="utf-8"
    )
    cm_array = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    pd.DataFrame(cm_array, index=class_names, columns=class_names).to_csv(
        out_path / f"{model_type}_confusion_matrix.csv"
    )
    save_confusion_matrix_plot(
        cm=cm_array,
        class_names=class_names,
        output_path=out_path / f"{model_type}_confusion_matrix.png",
        title=f"{spec['display_name']} — Test Confusion Matrix (Normalized)",
    )
    return metrics


def evaluate_all_models(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Evaluate both Baseline CNN and ResNet50 on the official test manifest."""
    rows: list[dict[str, Any]] = []
    for model_type in ("baseline_cnn", "resnet50_transfer"):
        m = evaluate_saved_model(
            model_type=model_type,
            manifest_dir=manifest_dir,
            output_dir=output_dir,
            batch_size=batch_size,
        )
        rows.append(
            {
                "model_type": m["model_type"],
                "display_name": m["display_name"],
                "num_samples": m["num_samples"],
                "accuracy": m["accuracy"],
                "macro_precision": m["macro_precision"],
                "macro_recall": m["macro_recall"],
                "macro_f1": m["macro_f1"],
                "weighted_precision": m["weighted_precision"],
                "weighted_recall": m["weighted_recall"],
                "weighted_f1": m["weighted_f1"],
            }
        )

    comparison_df = pd.DataFrame(rows)
    out_path = Path(output_dir)
    comparison_df.to_csv(out_path / "model_comparison.csv", index=False)
    (out_path / "model_comparison.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    return comparison_df


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for test-set evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained models on the official PlantVillage-38 test manifest."
    )
    parser.add_argument(
        "--model",
        choices=["baseline_cnn", "resnet50_transfer", "all"],
        default="all",
        help="Which model(s) to evaluate.",
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model == "all":
        df = evaluate_all_models(
            manifest_dir=args.manifest_dir,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
        )
        print(df.to_string(index=False))
        return

    metrics = evaluate_saved_model(
        model_type=args.model,
        model_path=args.model_path,
        manifest_dir=args.manifest_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )
    print(
        f"{metrics['display_name']} | Accuracy: {metrics['accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f} | Weighted F1: {metrics['weighted_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
