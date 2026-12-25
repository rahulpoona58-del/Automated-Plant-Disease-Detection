"""Baseline CNN model training script for 38-class PlantVillage classification."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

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

DEFAULT_MODEL_PATH = Path("models/baseline_cnn_best.keras")
DEFAULT_HISTORY_JSON = Path("outputs/baseline_cnn_history.json")
DEFAULT_HISTORY_CSV = Path("outputs/baseline_cnn_history.csv")
DEFAULT_EPOCHS = 10
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_DROPOUT_RATE = 0.3
DEFAULT_PATIENCE = 4


def _conv_block(
    x: tf.Tensor,
    filters: int,
    block_idx: int,
    strides: int = 1,
) -> tf.Tensor:
    """Apply Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D."""
    x = tf.keras.layers.Conv2D(
        filters,
        kernel_size=(3, 3),
        strides=strides,
        padding="same",
        use_bias=False,
        name=f"conv_block_{block_idx}_conv",
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"conv_block_{block_idx}_bn")(x)
    x = tf.keras.layers.Activation("relu", name=f"conv_block_{block_idx}_relu")(x)
    x = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2), name=f"conv_block_{block_idx}_pool"
    )(x)
    return x


def build_baseline_cnn(
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = 38,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
) -> tf.keras.Model:
    """Build a baseline convolutional neural network for 38-class leaf classification."""
    inputs = tf.keras.Input(shape=input_shape, name="rgb_image")
    x = inputs
    block_specs = [(24, 2), (48, 1), (96, 1), (192, 1)]
    for idx, (filters, strides) in enumerate(block_specs, start=1):
        x = _conv_block(x, filters=filters, block_idx=idx, strides=strides)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(128, use_bias=False, name="head_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Activation("relu", name="head_relu")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="predictions"
    )(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="baseline_cnn")


def _validate_manifest_class_consistency(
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


def run_smoke_test(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    batch_size: int = 8,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Verify manifest loading, train-only augmentation, output shape, and loss calculation."""
    set_global_seed(seed)
    train_df, val_df, _, class_mapping, _ = load_manifests(manifest_dir)
    _validate_manifest_class_consistency(train_df, val_df, class_mapping)
    num_classes = int(class_mapping["num_classes"])

    train_sub = train_df.head(batch_size * 2)
    val_sub = val_df.head(batch_size * 2)

    train_ds = create_tf_dataset(
        train_sub, batch_size=batch_size, shuffle=True, augment=True, seed=seed
    )
    val_ds = create_tf_dataset(
        val_sub, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )

    # Confirm augmentation is only applied to training (val is deterministic)
    val_b1, _ = next(iter(val_ds))
    val_b2, _ = next(iter(val_ds))
    val_det_diff = float(tf.reduce_max(tf.abs(val_b1 - val_b2)))
    if val_det_diff != 0.0:
        raise AssertionError(
            f"Validation dataset is non-deterministic (diff={val_det_diff}); expected no augmentation."
        )

    train_unaug_ds = create_tf_dataset(
        train_sub, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )
    train_aug_fixed_ds = create_tf_dataset(
        train_sub, batch_size=batch_size, shuffle=False, augment=True, seed=seed
    )
    tb_unaug, _ = next(iter(train_unaug_ds))
    tb_aug, _ = next(iter(train_aug_fixed_ds))
    train_aug_diff = float(tf.reduce_mean(tf.abs(tb_aug - tb_unaug)))
    if train_aug_diff <= 0.0:
        raise AssertionError("Training augmentation produced zero change on sample batch.")

    model = build_baseline_cnn(num_classes=num_classes)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

    sample_x, sample_y = next(iter(train_ds))
    preds = model(sample_x, training=False)
    expected_shape = (batch_size, num_classes)
    if tuple(preds.shape) != expected_shape:
        raise AssertionError(
            f"Model output shape mismatch: got {tuple(preds.shape)}, expected {expected_shape}"
        )

    loss_val = float(loss_fn(sample_y, preds))
    if not tf.math.is_finite(loss_val):
        raise AssertionError(f"Non-finite smoke-test loss: {loss_val}")

    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "smoke_check.keras"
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
            raise AssertionError("Smoke test ModelCheckpoint did not save a .keras file.")
        reloaded = tf.keras.models.load_model(ckpt_path)
        reloaded_preds = reloaded(sample_x[:2], training=False)
        if tuple(reloaded_preds.shape) != (2, num_classes):
            raise AssertionError(
                f"Smoke test reloaded shape mismatch: {tuple(reloaded_preds.shape)}"
            )
    elapsed = time.perf_counter() - start

    results = {
        "status": "passed",
        "num_classes": num_classes,
        "train_manifest_count": len(train_df),
        "val_manifest_count": len(val_df),
        "sample_input_shape": list(sample_x.shape),
        "sample_output_shape": list(preds.shape),
        "initial_loss": loss_val,
        "val_deterministic_max_diff": val_det_diff,
        "train_augmentation_mean_abs_diff": train_aug_diff,
        "smoke_epoch_seconds": round(elapsed, 3),
        "smoke_train_loss": float(fit_hist.history["loss"][0]),
        "smoke_val_loss": float(fit_hist.history["val_loss"][0]),
        "total_params": int(model.count_params()),
    }
    print(json.dumps(results, indent=2))
    return results


def train_baseline_cnn(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    history_json_path: str | Path = DEFAULT_HISTORY_JSON,
    history_csv_path: str | Path = DEFAULT_HISTORY_CSV,
    batch_size: int = BATCH_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    patience: int = DEFAULT_PATIENCE,
    seed: int = RANDOM_SEED,
    resume: bool = False,
) -> dict[str, Any]:
    """Train the baseline CNN on manifest splits and save checkpoint + history."""
    set_global_seed(seed)

    train_df, val_df, _, class_mapping, _ = load_manifests(manifest_dir)
    _validate_manifest_class_consistency(train_df, val_df, class_mapping)
    num_classes = int(class_mapping["num_classes"])

    train_ds = create_tf_dataset(
        train_df, batch_size=batch_size, shuffle=True, augment=True, seed=seed
    )
    val_ds = create_tf_dataset(
        val_df, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    hist_json_file = Path(history_json_path)
    hist_json_file.parent.mkdir(parents=True, exist_ok=True)
    hist_csv_file = Path(history_csv_path)
    hist_csv_file.parent.mkdir(parents=True, exist_ok=True)

    prior_df: pd.DataFrame | None = None
    initial_epoch = 0
    initial_val_acc_threshold = None

    if resume:
        if not model_file.is_file() or not hist_csv_file.is_file():
            raise FileNotFoundError(
                f"Cannot resume without existing '{model_file}' and '{hist_csv_file}'."
            )
        prior_df = pd.read_csv(hist_csv_file)
        if prior_df.empty:
            raise ValueError(f"Cannot resume from empty history file '{hist_csv_file}'.")
        initial_epoch = len(prior_df)
        initial_val_acc_threshold = float(prior_df["val_accuracy"].max())
        model = tf.keras.models.load_model(model_file)
        print(
            f"Resuming from '{model_file}' at epoch {initial_epoch + 1}/{epochs} "
            f"(prior best val_accuracy={initial_val_acc_threshold:.5f})"
        )
    else:
        model = build_baseline_cnn(
            input_shape=(*IMAGE_SIZE, 3),
            num_classes=num_classes,
            dropout_rate=dropout_rate,
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_file),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            initial_value_threshold=initial_val_acc_threshold,
            verbose=1,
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
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(hist_csv_file), append=resume),
    ]

    summary_lines: list[str] = []
    model.summary(print_fn=summary_lines.append)

    start_time = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=initial_epoch,
        epochs=epochs,
        shuffle=False,
        callbacks=callbacks,
        verbose=2,
    )
    total_seconds = time.perf_counter() - start_time

    # Verify saved checkpoint exists and loads cleanly
    if not model_file.is_file():
        raise FileNotFoundError(f"Expected model checkpoint not found at '{model_file}'")
    reloaded_model = tf.keras.models.load_model(model_file)
    sample_val_x, _ = next(iter(val_ds))
    reloaded_preds = reloaded_model(sample_val_x[:2], training=False)
    if tuple(reloaded_preds.shape) != (2, num_classes):
        raise AssertionError(
            f"Reloaded model output shape mismatch: {tuple(reloaded_preds.shape)}"
        )

    new_hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    if prior_df is not None:
        hist_dict: dict[str, list[float]] = {}
        for key in ("loss", "accuracy", "val_loss", "val_accuracy", "learning_rate"):
            prior_vals = (
                [float(v) for v in prior_df[key].tolist()]
                if key in prior_df.columns
                else []
            )
            new_vals = new_hist.get(key, [])
            if prior_vals or new_vals:
                hist_dict[key] = prior_vals + new_vals
    else:
        hist_dict = new_hist

    val_accs = hist_dict["val_accuracy"]
    best_epoch_idx = max(range(len(val_accs)), key=lambda i: val_accs[i])

    epochs_ran = len(val_accs)
    csv_cols = {
        "epoch": list(range(1, epochs_ran + 1)),
        "loss": hist_dict["loss"],
        "accuracy": hist_dict["accuracy"],
        "val_loss": hist_dict["val_loss"],
        "val_accuracy": hist_dict["val_accuracy"],
    }
    if "learning_rate" in hist_dict:
        csv_cols["learning_rate"] = hist_dict["learning_rate"]
    pd.DataFrame(csv_cols).to_csv(hist_csv_file, index=False)

    payload = {
        "model_name": model.name,
        "status": "completed",
        "training_seconds": round(total_seconds, 2),
        "epochs_configured": epochs,
        "epochs_completed": epochs_ran,
        "stopped_early": epochs_ran < epochs,
        "best_epoch": best_epoch_idx + 1,
        "best_val_accuracy": hist_dict["val_accuracy"][best_epoch_idx],
        "best_val_loss": hist_dict["val_loss"][best_epoch_idx],
        "config": {
            "manifest_dir": str(Path(manifest_dir).as_posix()),
            "model_path": str(model_file.as_posix()),
            "image_size": list(IMAGE_SIZE),
            "batch_size": batch_size,
            "learning_rate": learning_rate,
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
        },
        "total_params": int(model.count_params()),
        "checkpoint_bytes": model_file.stat().st_size,
        "class_mapping": class_mapping,
        "history": hist_dict,
        "architecture_summary": summary_lines,
    }
    hist_json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for baseline CNN training."""
    parser = argparse.ArgumentParser(
        description="Train Baseline CNN on PlantVillage-38 manifests."
    )
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--history-json", type=Path, default=DEFAULT_HISTORY_JSON)
    parser.add_argument("--history-csv", type=Path, default=DEFAULT_HISTORY_CSV)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--dropout-rate", type=float, default=DEFAULT_DROPOUT_RATE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from existing checkpoint and CSV history log.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run data-loading, shape, and loss smoke test without full training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(
            manifest_dir=args.manifest_dir,
            batch_size=8,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
        return

    result = train_baseline_cnn(
        manifest_dir=args.manifest_dir,
        model_path=args.model_path,
        history_json_path=args.history_json,
        history_csv_path=args.history_csv,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout_rate,
        patience=args.patience,
        seed=args.seed,
        resume=args.resume,
    )
    print(
        f"Training completed in {result['training_seconds']}s | "
        f"Best Epoch: {result['best_epoch']} | "
        f"Best Val Acc: {result['best_val_accuracy']:.4f} | "
        f"Checkpoint: {result['config']['model_path']} ({result['checkpoint_bytes']} bytes)"
    )


if __name__ == "__main__":
    main()
