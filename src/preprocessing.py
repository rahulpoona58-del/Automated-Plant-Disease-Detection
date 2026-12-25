"""Image preprocessing and data augmentation pipeline for PlantVillage-38."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data/PlantVillage_38")
DEFAULT_MANIFEST_DIR = Path("outputs/manifests")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_RATIO = 0.20
RANDOM_SEED = 42


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def inspect_image_file(file_path: Path) -> str:
    """Verify that an image file is readable as RGB and return its SHA-256 hex digest."""
    if not file_path.is_file():
        raise ValueError(f"Image file does not exist: '{file_path}'")
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            img.load()
            img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Unreadable image '{file_path}': {type(exc).__name__}: {exc}") from exc

    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def _scan_split_directory(
    split_dir: Path,
    class_to_idx: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Scan a split directory (`train` or `test`) and validate image readability."""
    records: list[dict[str, Any]] = []
    unreadable: list[dict[str, str]] = []

    for class_name in sorted(class_to_idx):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: '{class_dir}'")

        label_idx = class_to_idx[class_name]
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue
            try:
                sha256 = inspect_image_file(file_path)
            except ValueError as exc:
                logger.error("%s", exc)
                unreadable.append(
                    {
                        "filepath": str(file_path.as_posix()),
                        "class_name": class_name,
                        "error": str(exc),
                    }
                )
                continue

            records.append(
                {
                    "filepath": str(file_path.as_posix()),
                    "class_name": class_name,
                    "label": label_idx,
                    "sha256": sha256,
                }
            )

    return records, unreadable


def _split_train_val_leakage_free(
    clean_train_records: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split clean training records into stratified train/val while keeping SHA-256 groups intact."""
    groups_by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_train_records:
        groups_by_hash[rec["sha256"]].append(rec)

    unique_hashes = sorted(groups_by_hash.keys())
    group_labels: list[int] = []
    for h in unique_hashes:
        labels_in_group = {r["label"] for r in groups_by_hash[h]}
        if len(labels_in_group) != 1:
            raise ValueError(
                f"Duplicate image hash {h} spans multiple classes: {labels_in_group}"
            )
        group_labels.append(next(iter(labels_in_group)))

    train_hashes, val_hashes = train_test_split(
        unique_hashes,
        test_size=val_ratio,
        stratify=group_labels,
        random_state=seed,
    )

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for h in train_hashes:
        train_records.extend(groups_by_hash[h])
    for h in val_hashes:
        val_records.extend(groups_by_hash[h])

    train_records.sort(key=lambda r: (r["label"], r["filepath"]))
    val_records.sort(key=lambda r: (r["label"], r["filepath"]))
    return train_records, val_records


def build_and_save_manifests(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Inspect dataset splits, prevent cross-split duplicate leakage, and save manifests."""
    set_global_seed(seed)
    data_path = Path(data_dir)
    out_dir = Path(manifest_dir)
    train_dir = data_path / "train"
    test_dir = data_path / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'train' and 'test' directories under '{data_path}'"
        )

    train_classes = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    test_classes = sorted([p.name for p in test_dir.iterdir() if p.is_dir()])
    if train_classes != test_classes:
        raise ValueError(
            f"Train/test class mismatch: only_in_train={set(train_classes) - set(test_classes)}, "
            f"only_in_test={set(test_classes) - set(train_classes)}"
        )

    class_to_idx = {name: idx for idx, name in enumerate(train_classes)}
    idx_to_class = {idx: name for idx, name in enumerate(train_classes)}

    test_records, test_unreadable = _scan_split_directory(test_dir, class_to_idx)
    raw_train_records, train_unreadable = _scan_split_directory(train_dir, class_to_idx)

    # Preserve official test split; exclude any training image identical to a test image.
    test_by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in test_records:
        test_by_hash[rec["sha256"]].append(rec)

    clean_train_records: list[dict[str, Any]] = []
    excluded_cross_split_duplicates: list[dict[str, Any]] = []
    for rec in raw_train_records:
        if rec["sha256"] in test_by_hash:
            excluded_cross_split_duplicates.append(
                {
                    "excluded_split": "train",
                    "filepath": rec["filepath"],
                    "class_name": rec["class_name"],
                    "sha256": rec["sha256"],
                    "matching_test_files": [
                        {
                            "filepath": t["filepath"],
                            "class_name": t["class_name"],
                        }
                        for t in test_by_hash[rec["sha256"]]
                    ],
                }
            )
        else:
            clean_train_records.append(rec)

    train_records, val_records = _split_train_val_leakage_free(
        clean_train_records=clean_train_records,
        val_ratio=val_ratio,
        seed=seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train_records).to_csv(out_dir / "train_manifest.csv", index=False)
    pd.DataFrame(val_records).to_csv(out_dir / "val_manifest.csv", index=False)
    pd.DataFrame(test_records).to_csv(out_dir / "test_manifest.csv", index=False)

    class_mapping = {
        "num_classes": len(train_classes),
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
    }
    (out_dir / "class_mapping.json").write_text(
        json.dumps(class_mapping, indent=2), encoding="utf-8"
    )

    summary = {
        "data_dir": str(data_path.as_posix()),
        "manifest_dir": str(out_dir.as_posix()),
        "seed": seed,
        "val_ratio": val_ratio,
        "image_size": list(IMAGE_SIZE),
        "num_classes": len(train_classes),
        "raw_train_count": len(raw_train_records),
        "excluded_cross_split_duplicate_count": len(excluded_cross_split_duplicates),
        "excluded_cross_split_duplicates": excluded_cross_split_duplicates,
        "train_count": len(train_records),
        "val_count": len(val_records),
        "test_count": len(test_records),
        "unreadable_files": {
            "train": train_unreadable,
            "test": test_unreadable,
        },
    }
    (out_dir / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_manifests(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load saved train/val/test manifests, class mapping, and preprocessing summary."""
    base = Path(manifest_dir)
    required = [
        base / "train_manifest.csv",
        base / "val_manifest.csv",
        base / "test_manifest.csv",
        base / "class_mapping.json",
        base / "preprocessing_summary.json",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing preprocessing manifest files: {missing}. Run build_and_save_manifests() first."
        )

    train_df = pd.read_csv(base / "train_manifest.csv")
    val_df = pd.read_csv(base / "val_manifest.csv")
    test_df = pd.read_csv(base / "test_manifest.csv")
    class_mapping = json.loads((base / "class_mapping.json").read_text(encoding="utf-8"))
    summary = json.loads((base / "preprocessing_summary.json").read_text(encoding="utf-8"))
    return train_df, val_df, test_df, class_mapping, summary


def preprocess_image_bytes(
    image_bytes: tf.Tensor,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tf.Tensor:
    """Decode image bytes to RGB, resize to 224x224, and normalize pixels to [0, 1]."""
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, image_size, method=tf.image.ResizeMethod.BILINEAR)
    image = tf.cast(image, tf.float32) / 255.0
    return tf.clip_by_value(image, 0.0, 1.0)


def preprocess_pil_image(
    image: Image.Image,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Convert a PIL image to RGB, resize to 224x224, and normalize pixels to [0, 1]."""
    rgb_image = image.convert("RGB").resize(
        (image_size[1], image_size[0]), resample=Image.Resampling.BILINEAR
    )
    arr = np.asarray(rgb_image, dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def load_and_preprocess_image(
    file_path: str | Path,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Load an image file safely as RGB, resize to 224x224, and normalize to [0, 1]."""
    path = Path(file_path)
    if not path.is_file():
        raise ValueError(f"Image file does not exist: '{path}'")
    try:
        with Image.open(path) as img:
            img.load()
            return preprocess_pil_image(img, image_size=image_size)
    except Exception as exc:
        raise ValueError(f"Unreadable image '{path}': {type(exc).__name__}: {exc}") from exc


def build_augmentation_layer(seed: int = RANDOM_SEED) -> tf.keras.Sequential:
    """Create training-only augmentation layers for [0, 1]-normalized RGB images."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
            tf.keras.layers.RandomRotation(
                factor=0.15, fill_mode="reflect", seed=seed
            ),
            tf.keras.layers.RandomZoom(
                height_factor=(-0.15, 0.15), fill_mode="reflect", seed=seed
            ),
            tf.keras.layers.RandomBrightness(
                factor=0.15, value_range=(0.0, 1.0), seed=seed
            ),
        ],
        name="train_augmentation",
    )


def create_tf_dataset(
    manifest_df: pd.DataFrame,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = RANDOM_SEED,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tf.data.Dataset:
    """Build a preprocessed tf.data.Dataset from a split manifest DataFrame."""
    filepaths = manifest_df["filepath"].astype(str).tolist()
    labels = manifest_df["label"].astype(int).tolist()

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle:
        ds = ds.shuffle(
            buffer_size=len(filepaths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _load_and_preprocess(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw_bytes = tf.io.read_file(path)
        image = preprocess_image_bytes(raw_bytes, image_size=image_size)
        return image, label

    ds = ds.map(_load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if augment:
        aug_layer = build_augmentation_layer(seed=seed)

        def _augment_batch(images: tf.Tensor, batch_labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            augmented = aug_layer(images, training=True)
            return tf.clip_by_value(augmented, 0.0, 1.0), batch_labels

        ds = ds.map(_augment_batch, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)


def get_datasets(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    batch_size: int = BATCH_SIZE,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
    rebuild_manifests: bool = False,
) -> dict[str, Any]:
    """Return preprocessed train, validation, and test tf.data.Datasets and metadata."""
    set_global_seed(seed)
    manifest_path = Path(manifest_dir)
    if rebuild_manifests or not (manifest_path / "train_manifest.csv").is_file():
        build_and_save_manifests(
            data_dir=data_dir,
            manifest_dir=manifest_path,
            val_ratio=val_ratio,
            seed=seed,
        )

    train_df, val_df, test_df, class_mapping, summary = load_manifests(manifest_path)
    train_ds = create_tf_dataset(
        train_df, batch_size=batch_size, shuffle=True, augment=True, seed=seed
    )
    val_ds = create_tf_dataset(
        val_df, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )
    test_ds = create_tf_dataset(
        test_df, batch_size=batch_size, shuffle=False, augment=False, seed=seed
    )

    class_names = [
        class_mapping["idx_to_class"][str(i)]
        for i in range(class_mapping["num_classes"])
    ]
    return {
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "class_names": class_names,
        "num_classes": class_mapping["num_classes"],
        "summary": summary,
    }
