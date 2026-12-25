"""ResNet50 transfer learning and fine-tuning script for PlantVillage-38."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    BATCH_SIZE,
    DEFAULT_MANIFEST_DIR,
    IMAGE_SIZE,
    RANDOM_SEED,
    create_tf_dataset,
    load_manifests,
    set_global_seed,
)

DEFAULT_MODEL_PATH = Path("models/resnet50_transfer_best.keras")
DEFAULT_HISTORY_JSON = Path("outputs/resnet50_transfer_history.json")
DEFAULT_HISTORY_CSV = Path("outputs/resnet50_transfer_history.csv")
DEFAULT_RESUME_MODEL = Path("outputs/resnet50_transfer_resume.keras")
DEFAULT_RESUME_STATE = Path("outputs/resnet50_transfer_resume_state.json")

DEFAULT_FROZEN_EPOCHS = 4
DEFAULT_FINE_TUNE_EPOCHS = 3
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_FINE_TUNE_LR = 1e-5
DEFAULT_FINE_TUNE_LAYERS = 10
DEFAULT_DROPOUT_RATE = 0.3
DEFAULT_PATIENCE = 3


def apply_resnet50_preprocessing(images: tf.Tensor) -> tf.Tensor:
    """Convert [0, 1] RGB float32 images to ResNet50-preprocessed tensors once."""
    return tf.keras.applications.resnet50.preprocess_input(images * 255.0)


def create_resnet50_dataset(
    manifest_df: pd.DataFrame,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = RANDOM_SEED,
) -> tf.data.Dataset:
    """Build a preprocessed ResNet50 tf.data.Dataset from a split manifest."""
    ds = create_tf_dataset(
        manifest_df,
        batch_size=batch_size,
        shuffle=shuffle,
        augment=augment,
        seed=seed,
    )
    return ds.map(
        lambda images, labels: (apply_resnet50_preprocessing(images), labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)


def validate_manifest_class_consistency(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    class_mapping: dict[str, Any],
) -> None:
    """Verify manifest labels and class names match class_mapping.json exactly."""
    class_to_idx: dict[str, int] = class_mapping["class_to_idx"]
    expected_num_classes = int(class_mapping["num_classes"])

    for split_name, df in (("train", train_df), ("val", val_df)):
        if df.empty:
            raise ValueError(f"{split_name} manifest is empty.")
        pairs = df[["class_name", "label"]].drop_duplicates()
        for row in pairs.itertuples(index=False):
            if row.class_name not in class_to_idx:
                raise ValueError(
                    f"Unknown class '{row.class_name}' in {split_name} manifest."
                )
            if int(row.label) != int(class_to_idx[row.class_name]):
                raise ValueError(
                    f"Label mismatch in {split_name} manifest for '{row.class_name}': "
                    f"got {row.label}, expected {class_to_idx[row.class_name]}"
                )
        if df["label"].nunique() != expected_num_classes:
            raise ValueError(
                f"{split_name} manifest has {df['label'].nunique()} unique classes; "
                f"expected {expected_num_classes}"
            )


def build_resnet50_transfer_model(
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = 38,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build ResNet50 transfer-learning model with frozen ImageNet backbone."""
    base_model = tf.keras.applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="resnet50_input")
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="predictions"
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="resnet50_transfer")
    return model, base_model


def configure_fine_tuning(
    model: tf.keras.Model,
    unfreeze_last_n: int = DEFAULT_FINE_TUNE_LAYERS,
) -> dict[str, Any]:
    """Unfreeze only the final N non-BatchNorm layers of the ResNet50 backbone."""
    base_model = model.get_layer("resnet50")
    base_model.trainable = True

    total_backbone_layers = len(base_model.layers)
    freeze_until = max(0, total_backbone_layers - unfreeze_last_n)

    unfrozen_names: list[str] = []
    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            unfrozen_names.append(layer.name)

    return {
        "total_backbone_layers": total_backbone_layers,
        "frozen_backbone_layers": total_backbone_layers - len(unfrozen_names),
        "unfrozen_backbone_layers": len(unfrozen_names),
        "unfrozen_layer_names": unfrozen_names,
        "batch_norm_layers_kept_frozen": True,
        "trainable_params": sum(int(tf.size(w)) for w in model.trainable_weights),
        "non_trainable_params": sum(int(tf.size(w)) for w in model.non_trainable_weights),
    }


def _backbone_layer_stats(model: tf.keras.Model) -> dict[str, Any]:
    """Summarize frozen vs trainable backbone layers and model parameter counts."""
    base_model = model.get_layer("resnet50")
    trainable_layers = [l.name for l in base_model.layers if l.trainable]
    return {
        "total_backbone_layers": len(base_model.layers),
        "frozen_backbone_layers": len(base_model.layers) - len(trainable_layers),
        "unfrozen_backbone_layers": len(trainable_layers),
        "unfrozen_layer_names": trainable_layers,
        "total_params": int(model.count_params()),
        "trainable_params": sum(int(tf.size(w)) for w in model.trainable_weights),
        "non_trainable_params": sum(int(tf.size(w)) for w in model.non_trainable_weights),
    }


class _ResumeStateCallback(tf.keras.callbacks.Callback):
    """Persist per-epoch resume state alongside CSVLogger for long CPU runs."""

    def __init__(
        self,
        state_path: Path,
        phase: str,
        best_val_accuracy: float,
    ) -> None:
        super().__init__()
        self.state_path = state_path
        self.phase = phase
        self.best_val_accuracy = best_val_accuracy

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs = logs or {}
        val_acc = float(logs.get("val_accuracy", 0.0))
        if val_acc > self.best_val_accuracy:
            self.best_val_accuracy = val_acc
        state = {
            "phase": self.phase,
            "last_completed_epoch_1based": epoch + 1,
            "best_val_accuracy": self.best_val_accuracy,
        }
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_smoke_test(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    batch_size: int = 8,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Verify all 10 Stage 5 pre-training checks before running full training."""
    set_global_seed(seed)
    train_df, val_df, _, class_mapping, _ = load_manifests(manifest_dir)
    validate_manifest_class_consistency(train_df, val_df, class_mapping)
    num_classes = int(class_mapping["num_classes"])

    train_sub = train_df.head(batch_size * 2)
    val_sub = val_df.head(batch_size * 2)

    train_ds = create_resnet50_dataset(
        train_sub, batch_size=batch_size, shuffle=True, augment=True, seed=seed
    )
    val_ds = create_resnet50_dataset(
        val_sub, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )

    # Check validation determinism (no augmentation) and training augmentation
    val_b1, _ = next(iter(val_ds))
    val_b2, _ = next(iter(val_ds))
    val_det_diff = float(tf.reduce_max(tf.abs(val_b1 - val_b2)))
    if val_det_diff != 0.0:
        raise AssertionError(
            f"Validation dataset is non-deterministic (diff={val_det_diff})."
        )

    tr_unaug = create_resnet50_dataset(
        train_sub, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )
    tr_aug = create_resnet50_dataset(
        train_sub, batch_size=batch_size, shuffle=False, augment=True, seed=seed
    )
    tb_u, _ = next(iter(tr_unaug))
    tb_a, _ = next(iter(tr_aug))
    train_aug_diff = float(tf.reduce_mean(tf.abs(tb_a - tb_u)))
    if train_aug_diff <= 0.0:
        raise AssertionError("Training augmentation produced zero change.")

    # Verify ResNet50 preprocessing range (ImageNet-mean centered BGR, not [0, 1])
    sample_x, sample_y = next(iter(train_ds))
    if tuple(sample_x.shape) != (batch_size, *IMAGE_SIZE, 3):
        raise AssertionError(
            f"Unexpected input shape: {tuple(sample_x.shape)}"
        )
    x_min = float(tf.reduce_min(sample_x))
    x_max = float(tf.reduce_max(sample_x))
    if x_min >= 0.0 or x_max <= 1.0:
        raise AssertionError(
            f"ResNet50 preprocessing range looks unscaled/uncentered: [{x_min}, {x_max}]"
        )

    # Verify exact single-application reference match on [0, 1] -> ResNet50 input
    raw_01_ds = create_tf_dataset(
        val_sub, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )
    raw_01_x, _ = next(iter(raw_01_ds))
    expected_val = tf.keras.applications.resnet50.preprocess_input(raw_01_x * 255.0)
    preprocess_match_diff = float(tf.reduce_max(tf.abs(val_b1 - expected_val)))
    if preprocess_match_diff > 1e-4:
        raise AssertionError(
            f"ResNet50 preprocessing mismatch: max diff {preprocess_match_diff}"
        )

    model, base_model = build_resnet50_transfer_model(
        input_shape=(*IMAGE_SIZE, 3),
        num_classes=num_classes,
        dropout_rate=dropout_rate,
    )

    # Check frozen backbone layers are not trainable
    if base_model.trainable or any(l.trainable for l in base_model.layers):
        raise AssertionError("Backbone layers must all be frozen initially.")
    frozen_stats = _backbone_layer_stats(model)

    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    preds = model(sample_x, training=False)
    if tuple(preds.shape) != (batch_size, num_classes):
        raise AssertionError(
            f"Model output shape mismatch: {tuple(preds.shape)} != {(batch_size, num_classes)}"
        )

    initial_loss = float(loss_fn(sample_y, preds))
    if not tf.math.is_finite(initial_loss):
        raise AssertionError(f"Non-finite loss: {initial_loss}")

    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "smoke_resnet50.keras"
        ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        )
        fit_hist = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=1,
            shuffle=False,
            callbacks=[ckpt_cb],
            verbose=0,
        )
        if not ckpt_path.is_file():
            raise AssertionError("ModelCheckpoint failed to create .keras file.")
        reloaded = tf.keras.models.load_model(ckpt_path)
        reloaded_preds = reloaded(val_b1[:2], training=False)
        if tuple(reloaded_preds.shape) != (2, num_classes):
            raise AssertionError(
                f"Reloaded output shape mismatch: {tuple(reloaded_preds.shape)}"
            )
    elapsed = time.perf_counter() - start

    # Verify fine-tuning layer configuration logic preserves BatchNorm frozen
    ft_stats = configure_fine_tuning(model, unfreeze_last_n=DEFAULT_FINE_TUNE_LAYERS)
    ft_bn_trainable = any(
        isinstance(l, tf.keras.layers.BatchNormalization) and l.trainable
        for l in model.get_layer("resnet50").layers
    )
    if ft_bn_trainable:
        raise AssertionError("BatchNormalization layers must stay frozen during fine-tuning.")

    results = {
        "status": "passed",
        "num_classes": num_classes,
        "train_manifest_count": len(train_df),
        "val_manifest_count": len(val_df),
        "sample_input_shape": list(sample_x.shape),
        "preprocessed_input_range": [round(x_min, 4), round(x_max, 4)],
        "preprocess_reference_max_diff": preprocess_match_diff,
        "sample_output_shape": list(preds.shape),
        "initial_loss": initial_loss,
        "val_deterministic_max_diff": val_det_diff,
        "train_augmentation_mean_abs_diff": train_aug_diff,
        "frozen_backbone_layers": frozen_stats["frozen_backbone_layers"],
        "frozen_trainable_params": frozen_stats["trainable_params"],
        "fine_tune_preview_stats": ft_stats,
        "smoke_epoch_seconds": round(elapsed, 3),
        "smoke_train_loss": float(fit_hist.history["loss"][0]),
        "smoke_val_loss": float(fit_hist.history["val_loss"][0]),
    }
    print(json.dumps(results, indent=2))
    return results


def _build_phase_callbacks(
    phase: str,
    model_file: Path,
    resume_model_file: Path,
    resume_state_file: Path,
    hist_csv_file: Path,
    patience: int,
    initial_val_acc_threshold: float | None,
    append_csv: bool,
) -> list[tf.keras.callbacks.Callback]:
    """Create standard callbacks for frozen or fine-tuning phase."""
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_file),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            initial_value_threshold=initial_val_acc_threshold,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(resume_model_file),
            save_best_only=False,
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(hist_csv_file), append=append_csv),
        _ResumeStateCallback(
            state_path=resume_state_file,
            phase=phase,
            best_val_accuracy=initial_val_acc_threshold or 0.0,
        ),
    ]


def _read_existing_phase_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _save_combined_artifacts(
    model_file: Path,
    hist_json_file: Path,
    hist_csv_file: Path,
    frozen_csv: Path,
    ft_csv: Path,
    config_payload: dict[str, Any],
    class_mapping: dict[str, Any],
    frozen_stats: dict[str, Any],
    fine_tune_stats: dict[str, Any] | None,
    architecture_summary: list[str],
    total_seconds: float,
    status: str,
) -> dict[str, Any]:
    """Combine phase CSV logs into final CSV and JSON artifacts."""
    frames: list[pd.DataFrame] = []
    for phase_name, csv_path in (("frozen", frozen_csv), ("fine_tune", ft_csv)):
        df_phase = _read_existing_phase_csv(csv_path)
        if not df_phase.empty:
            df_phase["phase"] = phase_name
            df_phase["phase_epoch"] = list(range(1, len(df_phase) + 1))
            frames.append(df_phase)

    if not frames:
        raise ValueError("No epoch history recorded in either phase.")

    combined = pd.concat(frames, ignore_index=True)
    combined["epoch"] = list(range(1, len(combined) + 1))
    ordered_cols = [
        "epoch",
        "phase",
        "phase_epoch",
        "loss",
        "accuracy",
        "val_loss",
        "val_accuracy",
        "learning_rate",
    ]
    existing_cols = [c for c in ordered_cols if c in combined.columns]
    combined = combined[existing_cols]
    combined.to_csv(hist_csv_file, index=False)

    best_idx = int(combined["val_accuracy"].idxmax())
    best_row = combined.loc[best_idx]

    history_dict = {
        col: [
            v if col == "phase" else int(v) if col in ("epoch", "phase_epoch") else float(v)
            for v in combined[col].tolist()
        ]
        for col in existing_cols
    }

    payload = {
        "model_name": "resnet50_transfer",
        "status": status,
        "training_seconds": round(total_seconds, 2),
        "epochs_completed": int(len(combined)),
        "best_epoch": int(best_row["epoch"]),
        "best_phase": str(best_row["phase"]),
        "best_val_accuracy": float(best_row["val_accuracy"]),
        "best_val_loss": float(best_row["val_loss"]),
        "config": config_payload,
        "frozen_phase_layers": frozen_stats,
        "fine_tune_phase_layers": fine_tune_stats,
        "checkpoint_bytes": model_file.stat().st_size if model_file.is_file() else 0,
        "class_mapping": class_mapping,
        "history": history_dict,
        "architecture_summary": architecture_summary,
    }
    hist_json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def train_resnet50(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    history_json_path: str | Path = DEFAULT_HISTORY_JSON,
    history_csv_path: str | Path = DEFAULT_HISTORY_CSV,
    batch_size: int = BATCH_SIZE,
    frozen_epochs: int = DEFAULT_FROZEN_EPOCHS,
    fine_tune_epochs: int = DEFAULT_FINE_TUNE_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    fine_tune_lr: float = DEFAULT_FINE_TUNE_LR,
    fine_tune_layers: int = DEFAULT_FINE_TUNE_LAYERS,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    patience: int = DEFAULT_PATIENCE,
    seed: int = RANDOM_SEED,
    enable_fine_tuning: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    """Train ResNet50 transfer learning (frozen phase + optional fine-tuning)."""
    set_global_seed(seed)

    train_df, val_df, _, class_mapping, _ = load_manifests(manifest_dir)
    validate_manifest_class_consistency(train_df, val_df, class_mapping)
    num_classes = int(class_mapping["num_classes"])

    train_ds = create_resnet50_dataset(
        train_df, batch_size=batch_size, shuffle=True, augment=True, seed=seed
    )
    val_ds = create_resnet50_dataset(
        val_df, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    hist_json_file = Path(history_json_path)
    hist_json_file.parent.mkdir(parents=True, exist_ok=True)
    hist_csv_file = Path(history_csv_path)
    hist_csv_file.parent.mkdir(parents=True, exist_ok=True)

    frozen_csv = hist_csv_file.with_name("resnet50_frozen_progress.csv")
    ft_csv = hist_csv_file.with_name("resnet50_finetune_progress.csv")
    resume_model_file = DEFAULT_RESUME_MODEL
    resume_state_file = DEFAULT_RESUME_STATE

    resume_phase = "frozen"
    resume_epoch_in_phase = 0
    best_val_acc_so_far: float | None = None

    if resume:
        if not resume_state_file.is_file() or not resume_model_file.is_file():
            raise FileNotFoundError(
                f"Cannot resume without '{resume_state_file}' and '{resume_model_file}'."
            )
        state = json.loads(resume_state_file.read_text(encoding="utf-8"))
        resume_phase = state["phase"]
        resume_epoch_in_phase = int(state["last_completed_epoch_1based"])
        best_val_acc_so_far = float(state["best_val_accuracy"])
        print(
            f"Resuming ResNet50 from phase='{resume_phase}', "
            f"completed_epochs_in_phase={resume_epoch_in_phase}, "
            f"best_val_accuracy={best_val_acc_so_far:.5f}"
        )

    config_payload = {
        "manifest_dir": str(Path(manifest_dir).as_posix()),
        "model_path": str(model_file.as_posix()),
        "image_size": list(IMAGE_SIZE),
        "preprocessing_method": "src.preprocessing RGB [0,1] -> *255.0 -> tf.keras.applications.resnet50.preprocess_input",
        "batch_size": batch_size,
        "frozen_epochs_configured": frozen_epochs,
        "fine_tune_epochs_configured": fine_tune_epochs if enable_fine_tuning else 0,
        "learning_rate_frozen": learning_rate,
        "learning_rate_fine_tune": fine_tune_lr if enable_fine_tuning else None,
        "fine_tune_layers": fine_tune_layers if enable_fine_tuning else 0,
        "enable_fine_tuning": enable_fine_tuning,
        "optimizer": "Adam",
        "loss": "SparseCategoricalCrossentropy",
        "dropout_rate": dropout_rate,
        "early_stopping_monitor": "val_accuracy",
        "early_stopping_patience": patience,
        "seed": seed,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "num_classes": num_classes,
        "train_augmentation_enabled": True,
        "val_augmentation_enabled": False,
    }

    total_start = time.perf_counter()

    # --- Phase 1: Frozen Backbone ---
    if not resume or resume_phase == "frozen":
        if resume and resume_epoch_in_phase > 0:
            model = tf.keras.models.load_model(resume_model_file)
            append_frozen_csv = True
        else:
            model, _ = build_resnet50_transfer_model(
                input_shape=(*IMAGE_SIZE, 3),
                num_classes=num_classes,
                dropout_rate=dropout_rate,
            )
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )
            append_frozen_csv = False
            best_val_acc_so_far = None

        frozen_stats = _backbone_layer_stats(model)
        summary_lines: list[str] = []
        model.summary(print_fn=summary_lines.append)

        if resume_epoch_in_phase < frozen_epochs:
            frozen_callbacks = _build_phase_callbacks(
                phase="frozen",
                model_file=model_file,
                resume_model_file=resume_model_file,
                resume_state_file=resume_state_file,
                hist_csv_file=frozen_csv,
                patience=patience,
                initial_val_acc_threshold=best_val_acc_so_far,
                append_csv=append_frozen_csv,
            )
            print(
                f"\n=== Phase 1: Frozen ResNet50 Backbone "
                f"(epochs {resume_epoch_in_phase + 1}..{frozen_epochs}, lr={learning_rate}) ==="
            )
            model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=resume_epoch_in_phase,
                epochs=frozen_epochs,
                shuffle=False,
                callbacks=frozen_callbacks,
                verbose=2,
            )

        # Persist Phase 1 artifacts immediately before Phase 2
        fr_df = _read_existing_phase_csv(frozen_csv)
        best_val_acc_so_far = float(fr_df["val_accuracy"].max())
        _save_combined_artifacts(
            model_file=model_file,
            hist_json_file=hist_json_file,
            hist_csv_file=hist_csv_file,
            frozen_csv=frozen_csv,
            ft_csv=ft_csv,
            config_payload=config_payload,
            class_mapping=class_mapping,
            frozen_stats=frozen_stats,
            fine_tune_stats=None,
            architecture_summary=summary_lines,
            total_seconds=time.perf_counter() - total_start,
            status="frozen_phase_completed",
        )
        # Prepare for Phase 2 from the best frozen model
        model = tf.keras.models.load_model(model_file)
        ft_initial_epoch = 0
        append_ft_csv = False
    else:
        # Resuming directly inside fine-tune phase
        model = tf.keras.models.load_model(resume_model_file)
        if hist_json_file.is_file():
            prior_payload = json.loads(hist_json_file.read_text(encoding="utf-8"))
            frozen_stats = prior_payload.get("frozen_phase_layers") or _backbone_layer_stats(model)
        else:
            frozen_stats = _backbone_layer_stats(model)
        summary_lines = []
        model.summary(print_fn=summary_lines.append)
        ft_initial_epoch = resume_epoch_in_phase
        append_ft_csv = True

    fine_tune_stats: dict[str, Any] | None = None
    if enable_fine_tuning and fine_tune_epochs > 0:
        if not resume or resume_phase == "frozen":
            fine_tune_stats = configure_fine_tuning(
                model, unfreeze_last_n=fine_tune_layers
            )
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )
            summary_lines = []
            model.summary(print_fn=summary_lines.append)
        else:
            fine_tune_stats = _backbone_layer_stats(model)

        if ft_initial_epoch < fine_tune_epochs:
            ft_callbacks = _build_phase_callbacks(
                phase="fine_tune",
                model_file=model_file,
                resume_model_file=resume_model_file,
                resume_state_file=resume_state_file,
                hist_csv_file=ft_csv,
                patience=max(2, patience - 1),
                initial_val_acc_threshold=best_val_acc_so_far,
                append_csv=append_ft_csv,
            )
            print(
                f"\n=== Phase 2: Fine-Tuning Final {fine_tune_stats['unfrozen_backbone_layers']} "
                f"ResNet50 Layers (epochs {ft_initial_epoch + 1}..{fine_tune_epochs}, lr={fine_tune_lr}) ==="
            )
            model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=ft_initial_epoch,
                epochs=fine_tune_epochs,
                shuffle=False,
                callbacks=ft_callbacks,
                verbose=2,
            )

    total_seconds = time.perf_counter() - total_start

    # Verify best saved checkpoint loads cleanly
    if not model_file.is_file():
        raise FileNotFoundError(f"Expected ResNet50 checkpoint not found at '{model_file}'")
    reloaded = tf.keras.models.load_model(model_file)
    sample_val_x, _ = next(iter(val_ds))
    reloaded_preds = reloaded(sample_val_x[:2], training=False)
    if tuple(reloaded_preds.shape) != (2, num_classes):
        raise AssertionError(
            f"Reloaded ResNet50 output shape mismatch: {tuple(reloaded_preds.shape)}"
        )

    payload = _save_combined_artifacts(
        model_file=model_file,
        hist_json_file=hist_json_file,
        hist_csv_file=hist_csv_file,
        frozen_csv=frozen_csv,
        ft_csv=ft_csv,
        config_payload=config_payload,
        class_mapping=class_mapping,
        frozen_stats=frozen_stats,
        fine_tune_stats=fine_tune_stats,
        architecture_summary=summary_lines,
        total_seconds=total_seconds,
        status="completed",
    )

    # Clean up temporary resume files after successful completion
    for tmp_file in (resume_model_file, resume_state_file, frozen_csv, ft_csv):
        tmp_file.unlink(missing_ok=True)

    return payload


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for ResNet50 transfer learning."""
    parser = argparse.ArgumentParser(
        description="Train ResNet50 transfer learning model on PlantVillage-38 manifests."
    )
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--history-json", type=Path, default=DEFAULT_HISTORY_JSON)
    parser.add_argument("--history-csv", type=Path, default=DEFAULT_HISTORY_CSV)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--frozen-epochs", type=int, default=DEFAULT_FROZEN_EPOCHS)
    parser.add_argument("--fine-tune-epochs", type=int, default=DEFAULT_FINE_TUNE_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--fine-tune-lr", type=float, default=DEFAULT_FINE_TUNE_LR)
    parser.add_argument("--fine-tune-layers", type=int, default=DEFAULT_FINE_TUNE_LAYERS)
    parser.add_argument("--dropout-rate", type=float, default=DEFAULT_DROPOUT_RATE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--no-fine-tune",
        action="store_true",
        help="Skip the fine-tuning phase and run frozen-backbone training only.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted training from saved resume checkpoint and progress logs.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run all pre-training verification checks without full training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(
            manifest_dir=args.manifest_dir,
            batch_size=8,
            learning_rate=args.learning_rate,
            dropout_rate=args.dropout_rate,
            seed=args.seed,
        )
        return

    result = train_resnet50(
        manifest_dir=args.manifest_dir,
        model_path=args.model_path,
        history_json_path=args.history_json,
        history_csv_path=args.history_csv,
        batch_size=args.batch_size,
        frozen_epochs=args.frozen_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        learning_rate=args.learning_rate,
        fine_tune_lr=args.fine_tune_lr,
        fine_tune_layers=args.fine_tune_layers,
        dropout_rate=args.dropout_rate,
        patience=args.patience,
        seed=args.seed,
        enable_fine_tuning=not args.no_fine_tune,
        resume=args.resume,
    )
    print(
        f"ResNet50 training completed in {result['training_seconds']}s | "
        f"Best Epoch: {result['best_epoch']} ({result['best_phase']}) | "
        f"Best Val Acc: {result['best_val_accuracy']:.4f} | "
        f"Checkpoint: {result['config']['model_path']} ({result['checkpoint_bytes']} bytes)"
    )


if __name__ == "__main__":
    main()
