
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import tensorflow as tf

from model_config import IMAGE_SIZE
from models.losses import normalize_landmarks

SOURCE_DATASET = "dataset"
SOURCE_AUGMENTATION = "augmentation"


@dataclass(frozen=True)
class SampleRecord:
    """One image, its landmark file, and its integer class id."""

    image_path: str
    landmark_path: str
    image_relative: str
    landmark_relative: str
    identity: str
    class_id: int
    source_root: str


def load_class_mapping(path: Path) -> dict:
    """Load an identity-to-id mapping and require ids ``0 .. N-1``."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("mapping"), dict):
        payload = payload["mapping"]
    if not isinstance(payload, dict) or not payload:
        raise ValueError("class mapping must be a non-empty object")
    mapping = {}
    for identity, class_id in payload.items():
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError(f"class id for {identity} must be an integer")
        mapping[str(identity)] = class_id
    ids = sorted(mapping.values())
    if ids != list(range(len(mapping))):
        raise ValueError("class ids must be the contiguous range 0 .. N-1 without duplicates")
    return mapping


def class_count(mapping: dict) -> int:
    return len(mapping)


def compute_class_weights(class_ids, num_classes: int) -> tuple:
    """Balanced weights from training labels only.

    ``weight_c = n_samples / (n_classes * count_c)``. Every class must occur
    at least once. Validation and test labels are not an input to this function.
    """

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    counts = [0] * num_classes
    total = 0
    for class_id in class_ids:
        class_id = int(class_id)
        if class_id < 0 or class_id >= num_classes:
            raise ValueError(f"training class id {class_id} is outside 0 .. {num_classes - 1}")
        counts[class_id] += 1
        total += 1
    if total == 0:
        raise ValueError("cannot compute class weights without training records")
    missing = [index for index, count in enumerate(counts) if count == 0]
    if missing:
        raise ValueError(
            "class weighting requires every class in the training records; "
            f"{len(missing)} classes are absent"
        )
    scale = float(total) / float(num_classes)
    return tuple(scale / count for count in counts)


def _reject_test_manifest(path: Path) -> None:
    if path.name == "test.csv":
        raise ValueError("Refusing to read the test manifest.")


def _relative_field(value: str, field: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"{field} must be relative to its configured root")
    if not value or ".." in path.parts:
        raise ValueError(f"{field} must be a relative path inside its configured root")
    return path


def _class_id(row: dict, mapping: dict, identity: str) -> int:
    if identity not in mapping:
        raise ValueError(f"{identity} is not in the class mapping")
    try:
        class_id = int(row["class_id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{identity} is missing an integer class_id") from exc
    if class_id != mapping[identity]:
        raise ValueError(
            f"{identity} has class_id {class_id}, but the class mapping says {mapping[identity]}"
        )
    return class_id


def _record(image_root: Path, landmark_root: Path, image_relative: Path, landmark_relative: Path, identity: str, class_id: int, source_root: str) -> SampleRecord:
    return SampleRecord(
        image_path=str((image_root / image_relative).resolve()),
        landmark_path=str((landmark_root / landmark_relative).resolve()),
        image_relative=image_relative.as_posix(),
        landmark_relative=landmark_relative.as_posix(),
        identity=identity,
        class_id=class_id,
        source_root=source_root,
    )


def read_manifest(path, dataset_root, augmentation_root, class_mapping) -> list:
    """Read a training or validation manifest without opening images."""

    manifest = Path(path)
    _reject_test_manifest(manifest)
    dataset_root = Path(dataset_root)
    augmentation_root = Path(augmentation_root)
    records = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        if not fields:
            raise ValueError(f"{manifest} has no header")
        augmented = "source_root" in fields
        split_manifest = "relative_path" in fields
        if augmented:
            required = {"source_root", "image_path", "landmark_path", "identity", "class_id"}
        elif split_manifest:
            required = {"relative_path", "identity", "landmark_relative_path", "class_id"}
        else:
            raise ValueError(f"{manifest} is not a training or validation manifest")
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"{manifest} is missing columns {missing}")
        for row in reader:
            if str(row.get("split", "")).strip().lower() == "test":
                raise ValueError("Refusing to read test-split rows.")
            identity = row["identity"]
            class_id = _class_id(row, class_mapping, identity)
            if augmented:
                source_root = row["source_root"].strip()
                if source_root == SOURCE_DATASET:
                    root = dataset_root
                elif source_root == SOURCE_AUGMENTATION:
                    root = augmentation_root
                else:
                    raise ValueError(f"unsupported source_root {source_root!r}")
                image_relative = _relative_field(row["image_path"], "image_path")
                landmark_relative = _relative_field(row["landmark_path"], "landmark_path")
                records.append(
                    _record(root, root, image_relative, landmark_relative, identity, class_id, source_root)
                )
            else:
                image_relative = _relative_field(row["relative_path"], "relative_path")
                landmark_relative = _relative_field(
                    row["landmark_relative_path"], "landmark_relative_path"
                )
                records.append(
                    _record(
                        dataset_root,
                        dataset_root,
                        image_relative,
                        landmark_relative,
                        identity,
                        class_id,
                        SOURCE_DATASET,
                    )
                )
    if not records:
        raise ValueError(f"{manifest} has no records")
    return records


def _parallel(value):
    if value is None or value == "autotune":
        return tf.data.AUTOTUNE
    return int(value)


def _decoder(include_landmarks: bool):
    def decode(image_path, landmark_path, class_id):
        image = tf.io.decode_image(
            tf.io.read_file(image_path),
            channels=3,
            expand_animations=False,
        )
        image = tf.cast(image, tf.float32)
        image = tf.debugging.check_numerics(image, "image is not finite")
        shape = tf.shape(image)
        image_checks = [
            tf.debugging.assert_equal(shape[0], IMAGE_SIZE, message="expected a 250-pixel image height"),
            tf.debugging.assert_equal(shape[1], IMAGE_SIZE, message="expected a 250-pixel image width"),
            tf.debugging.assert_equal(shape[2], 3, message="expected three RGB channels"),
        ]
        with tf.control_dependencies(image_checks):
            image = tf.identity(image)
        image.set_shape((IMAGE_SIZE, IMAGE_SIZE, 3))
        label = tf.cast(class_id, tf.int32)
        label.set_shape(())
        targets = {"face_recognition": label}
        if include_landmarks:
            text = tf.strings.regex_replace(tf.io.read_file(landmark_path), "\r", "")
            numbers = tf.strings.to_number(tf.strings.split(tf.strings.strip(text)), tf.float32)
            numbers = tf.debugging.check_numerics(numbers, "landmark coordinates are not finite")
            landmark_checks = [
                tf.debugging.assert_equal(tf.size(numbers), 10, message="expected 10 landmark numbers"),
                tf.debugging.assert_greater_equal(
                    numbers,
                    0.0,
                    message="raw landmark coordinates must satisfy 0 <= value < 250",
                ),
                tf.debugging.assert_less(
                    numbers,
                    tf.cast(IMAGE_SIZE, tf.float32),
                    message="raw landmark coordinates must satisfy 0 <= value < 250",
                ),
            ]
            with tf.control_dependencies(landmark_checks):
                coordinates = tf.reshape(numbers, (5, 2))
            coordinates.set_shape((5, 2))
            targets["landmarks"] = normalize_landmarks(coordinates)
        return image, targets

    return decode


def make_dataset(
    records,
    batch_size: int,
    include_landmarks: bool,
    shuffle: bool,
    seed: int,
    num_parallel_calls="autotune",
    prefetch="autotune",
):
    """Build a batched dataset. Shuffling happens before image decoding."""

    if not records:
        raise ValueError("dataset has no records")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    paths = [record.image_path for record in records]
    landmarks = [record.landmark_path for record in records]
    labels = [int(record.class_id) for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, landmarks, labels))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(records),
            seed=int(seed),
            reshuffle_each_iteration=True,
        )
    dataset = dataset.map(
        _decoder(include_landmarks),
        num_parallel_calls=_parallel(num_parallel_calls),
    )
    dataset = dataset.batch(int(batch_size), drop_remainder=False)
    dataset = dataset.prefetch(_parallel(prefetch))
    options = tf.data.Options()
    options.deterministic = True
    return dataset.with_options(options)


def decode_record(record: SampleRecord, include_landmarks: bool = True):
    """Decode one record with the same function the dataset uses."""

    dataset = tf.data.Dataset.from_tensors(
        (record.image_path, record.landmark_path, record.class_id)
    )
    dataset = dataset.map(_decoder(include_landmarks))
    image, targets = next(iter(dataset))
    return image, targets


def dataset_type_names(dataset) -> list:
    """Walk the tf.data pipeline for tests that check cache and shuffle."""

    names = []
    current = dataset
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        names.append(type(current).__name__)
        current = getattr(current, "_input_dataset", None)
    return names
