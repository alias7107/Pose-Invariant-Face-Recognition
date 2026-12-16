"""Tests for data loading, metrics, shuffling, and training configuration."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ["KERAS_HOME"] = tempfile.mkdtemp(prefix="pifr-train-test-")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from data_pipeline import (
    compute_class_weights,
    dataset_type_names,
    decode_record,
    load_class_mapping,
    make_dataset,
    read_manifest,
)
from metrics import (
    IMAGE_DIAGONAL_PIXELS,
    DiagonalNormalizedMeanError,
    InterocularNormalizedMeanError,
    MeanEuclideanLandmarkError,
    NearZeroInterocularCount,
    NormalizedCoordinateMSE,
    PixelCoordinateMSE,
)
from model_config import LANDMARK_NORMALIZATION_DIVISOR, VARIANTS
from models.losses import normalize_landmarks
from models.model_factory import forward_outputs
from train import (
    HistoryWriter,
    LastWeightsCheckpoint,
    _ordered,
    completed_epochs,
    ensure_optimizer_slots,
    load_optimizer_arrays,
    optimizer_arrays,
    numeric_logs,
    resolve_experiment_paths,
    restore_optimizer_state,
    save_optimizer_state,
)
from training_config import TrainingConfig, apply_overrides, load_training_config

REVISION = Path(__file__).resolve().parent


def _write_image(path: Path, color, image_format=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (250, 250), color)
    image.save(path, format=image_format)


def _write_landmarks(path: Path, coordinates) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{float(x):.17g} {float(y):.17g}" for x, y in coordinates]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mapping(identities):
    return {identity: index for index, identity in enumerate(identities)}


def _coordinates(x_value=40.0):
    return np.array(
        [[40.0, 50.0], [160.0, 55.0], [x_value, 90.0], [70.0, 140.0], [150.0, 145.0]],
        dtype=np.float64,
    )


class ConfigurationTests(unittest.TestCase):
    def test_json_configs_share_provisional_settings(self) -> None:
        payloads = {}
        for variant in VARIANTS:
            path = REVISION / "configs" / f"{variant}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            expected = TrainingConfig(
                experiment_name=variant,
                variant=variant,
                output_dir=f"revision/outputs/experiments/{variant}",
            ).to_dict()
            self.assertEqual(payload, expected)
            self.assertNotIn("/Users/", path.read_text(encoding="utf-8"))
            payloads[variant] = payload
        shared = set(payloads["fusion_mtl"]) - {
            "experiment_name",
            "variant",
            "output_dir",
            "landmark_loss_weight",
        }
        for variant, payload in payloads.items():
            for key in shared:
                self.assertEqual(payload[key], payloads["fusion_mtl"][key])
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(payload["batch_size"], 32)
            self.assertEqual(payload["epochs"], 40)
            self.assertAlmostEqual(payload["learning_rate"], 1e-4)
            self.assertEqual(payload["optimizer"], "adam")
            self.assertEqual(payload["recognition_weights"], "imagenet")
            self.assertEqual(payload["landmark_weights"], "imagenet")
            self.assertTrue(payload["freeze_batch_norm"])
            self.assertEqual(payload["early_stopping_patience"], 7)
            self.assertFalse(payload["mixed_precision"])
            self.assertFalse(payload["allow_frozen_random_backbone"])
            self.assertEqual(payload["dataset_root"], "")
        self.assertEqual(payloads["fusion_no_landmark_supervision"]["landmark_loss_weight"], 0.0)
        self.assertEqual(payloads["fusion_mtl"]["landmark_loss_weight"], 1.0)

    def test_unsupervised_fusion_loss_weight_stays_zero(self) -> None:
        config = TrainingConfig(
            experiment_name="ablation",
            variant="fusion_no_landmark_supervision",
            landmark_loss_weight=1.0,
        )
        self.assertEqual(config.landmark_loss_weight, 0.0)
        overridden = apply_overrides(config, {"landmark_loss_weight": 4.0, "learning_rate": 0.002})
        self.assertEqual(overridden.landmark_loss_weight, 0.0)
        self.assertAlmostEqual(overridden.learning_rate, 0.002)

    def test_frozen_random_backbone_is_rejected_without_smoke_override(self) -> None:
        with self.assertRaises(ValueError):
            TrainingConfig(
                experiment_name="random",
                variant="fusion_mtl",
                recognition_weights=None,
                landmark_weights="imagenet",
                freeze_batch_norm=False,
            )
        with self.assertRaises(ValueError):
            TrainingConfig(
                experiment_name="random",
                variant="recognition_only",
                recognition_weights=None,
                freeze_recognition_except_last_n=None,
                freeze_batch_norm=True,
            )
        allowed = TrainingConfig(
            experiment_name="random",
            variant="recognition_only",
            recognition_weights=None,
            freeze_recognition_except_last_n=None,
            freeze_batch_norm=False,
        )
        self.assertIsNone(allowed.recognition_weights)
        pretrained = TrainingConfig(
            experiment_name="pretrained",
            variant="fusion_mtl",
            recognition_weights="imagenet",
            landmark_weights="imagenet",
        )
        self.assertTrue(pretrained.freeze_batch_norm)
        smoke = TrainingConfig(
            experiment_name="smoke",
            variant="fusion_mtl",
            recognition_weights=None,
            landmark_weights=None,
            allow_frozen_random_backbone=True,
        )
        self.assertTrue(smoke.allow_frozen_random_backbone)

    def test_cli_overrides_and_path_guards(self) -> None:
        from train import _parser

        args = _parser().parse_args(
            ["--config", "cfg.json", "--batch-size", "2", "--no-mixed-precision", "--recognition-weights", "none"]
        )
        self.assertEqual(args.batch_size, 2)
        self.assertFalse(args.mixed_precision)
        self.assertEqual(args.recognition_weights, "none")
        self.assertIsNone(args.learning_rate)
        loaded = load_training_config(REVISION / "configs" / "recognition_only.json")
        with self.assertRaises(ValueError):
            apply_overrides(loaded, {"recognition_weights": args.recognition_weights})
        updated = apply_overrides(loaded, {"batch_size": args.batch_size})
        self.assertEqual(updated.batch_size, 2)
        self.assertEqual(updated.recognition_weights, "imagenet")

    def test_refuses_test_manifest_and_dataset_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "images"
            dataset.mkdir()
            augmentation = root / "augmentation"
            augmentation.mkdir()
            mapping = root / "class_mapping.json"
            mapping.write_text(json.dumps({"person": 0, "other": 1}), encoding="utf-8")
            train_csv = root / "train.csv"
            val_csv = root / "validation.csv"
            train_csv.write_text("header\n", encoding="utf-8")
            val_csv.write_text("header\n", encoding="utf-8")
            config = TrainingConfig(
                experiment_name="paths",
                variant="recognition_only",
                dataset_root=str(dataset),
                augmentation_root=str(augmentation),
                train_manifest=str(train_csv),
                validation_manifest=str(val_csv),
                class_mapping=str(mapping),
                output_dir=str(root / "output"),
                recognition_weights="imagenet",
            )
            resolved = resolve_experiment_paths(config)
            self.assertEqual(resolved["dataset_root"], dataset.resolve())
            config.validation_manifest = str(root / "test.csv")
            with self.assertRaises(ValueError):
                resolve_experiment_paths(config)
            config.validation_manifest = str(val_csv)
            config.output_dir = str(dataset / "inside")
            with self.assertRaises(ValueError):
                resolve_experiment_paths(config)
            config.output_dir = str(root / "output")
            config.dataset_root = ""
            with self.assertRaises(ValueError):
                resolve_experiment_paths(config)


class DataPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "images"
        self.augmentation = self.root / "augmentation"
        self.identities = ["person", "other"]
        self.mapping = _mapping(self.identities)
        self.mapping_path = self.root / "class_mapping.json"
        self.mapping_path.write_text(json.dumps(self.mapping), encoding="utf-8")
        self.original = self.dataset / "person" / "original.png"
        self.augmented = self.augmentation / "person" / "aug.png"
        self.jpeg = self.dataset / "other" / "photo.jpg"
        _write_image(self.original, (255, 0, 0))
        _write_image(self.augmented, (0, 255, 0))
        _write_image(self.jpeg, (255, 0, 0), image_format="JPEG")
        self.original_landmarks = self.dataset / "person" / "original.txt"
        self.augmented_landmarks = self.augmentation / "person" / "aug.txt"
        self.jpeg_landmarks = self.dataset / "other" / "photo.txt"
        _write_landmarks(self.original_landmarks, _coordinates(0.0))
        _write_landmarks(self.augmented_landmarks, _coordinates(249.5))
        _write_landmarks(self.jpeg_landmarks, _coordinates(80.0))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_training_csv(self, path: Path, rows) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["source_root", "image_path", "landmark_path", "identity", "class_id"],
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_resolves_roots_and_accepts_fractional_coordinates(self) -> None:
        manifest = self.root / "train.csv"
        self._write_training_csv(
            manifest,
            [
                {
                    "source_root": "dataset",
                    "image_path": "person/original.png",
                    "landmark_path": "person/original.txt",
                    "identity": "person",
                    "class_id": 0,
                },
                {
                    "source_root": "augmentation",
                    "image_path": "person/aug.png",
                    "landmark_path": "person/aug.txt",
                    "identity": "person",
                    "class_id": 0,
                },
            ],
        )
        records = read_manifest(manifest, self.dataset, self.augmentation, self.mapping)
        self.assertEqual(records[0].image_path, str(self.original.resolve()))
        self.assertEqual(records[1].image_path, str(self.augmented.resolve()))
        image, targets = decode_record(records[1], include_landmarks=True)
        pixels = image.numpy()
        self.assertEqual(pixels.shape, (250, 250, 3))
        self.assertEqual(pixels.dtype, np.float32)
        np.testing.assert_array_equal(pixels, np.full((250, 250, 3), (0, 255, 0), dtype=np.float32))
        self.assertGreater(float(pixels.max()), 1.0)
        normalized = targets["landmarks"].numpy()
        expected = normalize_landmarks(tf.constant(_coordinates(249.5), tf.float32)).numpy()
        np.testing.assert_allclose(normalized, expected, atol=1e-6)
        self.assertGreater(float(normalized[2, 0]), 1.0)
        np.testing.assert_allclose(
            normalized[2, 0],
            np.float32(249.5) / np.float32(LANDMARK_NORMALIZATION_DIVISOR),
        )
        self.assertEqual(int(targets["face_recognition"].numpy()), 0)

    def test_jpeg_channel_order_and_validation_schema(self) -> None:
        manifest = self.root / "validation.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["relative_path", "identity", "landmark_relative_path", "class_id", "split"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "relative_path": "other/photo.jpg",
                    "identity": "other",
                    "landmark_relative_path": "other/photo.txt",
                    "class_id": 1,
                    "split": "validation",
                }
            )
        records = read_manifest(manifest, self.dataset, self.augmentation, self.mapping)
        image, targets = decode_record(records[0], True)
        decoded = image.numpy()
        pil = np.asarray(Image.open(self.jpeg).convert("RGB"), dtype=np.int16)
        rgb_error = int(np.max(np.abs(pil - decoded)))
        bgr_error = int(np.max(np.abs(pil - decoded[..., ::-1])))
        self.assertLess(rgb_error, bgr_error)
        self.assertLessEqual(rgb_error, 10)
        self.assertGreater(float(decoded[..., 0].mean()), float(decoded[..., 2].mean()) + 100.0)
        self.assertEqual(int(targets["face_recognition"].numpy()), self.mapping["other"])

    def test_rejects_out_of_range_coordinates_without_clipping(self) -> None:
        manifest = self.root / "bounds.csv"
        landmark = self.dataset / "person" / "bad.txt"
        _write_landmarks(landmark, _coordinates(250.0))
        self._write_training_csv(
            manifest,
            [
                {
                    "source_root": "dataset",
                    "image_path": "person/original.png",
                    "landmark_path": "person/bad.txt",
                    "identity": "person",
                    "class_id": 0,
                }
            ],
        )
        records = read_manifest(manifest, self.dataset, self.augmentation, self.mapping)
        dataset = make_dataset(records, 1, True, False, 1, 1, 1)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            next(iter(dataset))
        _write_landmarks(landmark, _coordinates(-0.1))
        with self.assertRaises(tf.errors.InvalidArgumentError):
            next(iter(make_dataset(records, 1, True, False, 1, 1, 1)))

    def test_class_mapping_and_test_manifest_guards(self) -> None:
        broken = self.root / "broken.json"
        broken.write_text(json.dumps({"person": 0, "other": 2}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_class_mapping(broken)
        manifest = self.root / "mismatch.csv"
        self._write_training_csv(
            manifest,
            [
                {
                    "source_root": "dataset",
                    "image_path": "person/original.png",
                    "landmark_path": "person/original.txt",
                    "identity": "person",
                    "class_id": 1,
                }
            ],
        )
        with self.assertRaises(ValueError):
            read_manifest(manifest, self.dataset, self.augmentation, self.mapping)
        missing = self.root / "test.csv"
        self.assertFalse(missing.exists())
        with self.assertRaises(ValueError):
            read_manifest(missing, self.dataset, self.augmentation, self.mapping)
        self.assertFalse(missing.exists())
        split_manifest = self.root / "hidden_test.csv"
        with split_manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["relative_path", "identity", "landmark_relative_path", "class_id", "split"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "relative_path": "other/photo.jpg",
                    "identity": "other",
                    "landmark_relative_path": "other/photo.txt",
                    "class_id": 1,
                    "split": "test",
                }
            )
        with self.assertRaises(ValueError):
            read_manifest(split_manifest, self.dataset, self.augmentation, self.mapping)

    def test_shuffle_is_reproducible_and_validation_is_ordered(self) -> None:
        rows = []
        identities = [f"id{index}" for index in range(8)]
        mapping = _mapping(identities)
        for index, identity in enumerate(identities):
            image = self.dataset / identity / "face.png"
            landmark = self.dataset / identity / "face.txt"
            _write_image(image, (index, 10, 20))
            _write_landmarks(landmark, _coordinates(20.0 + index))
            rows.append(
                {
                    "source_root": "dataset",
                    "image_path": f"{identity}/face.png",
                    "landmark_path": f"{identity}/face.txt",
                    "identity": identity,
                    "class_id": index,
                }
            )
        manifest = self.root / "shuffle.csv"
        self._write_training_csv(manifest, rows)
        records = read_manifest(manifest, self.dataset, self.augmentation, mapping)
        training = records[:8]
        validation = records[:5]

        def labels(dataset):
            values = []
            for _image, targets in dataset:
                values.extend(targets["face_recognition"].numpy().tolist())
            return values

        first_dataset = make_dataset(training, 3, True, True, 42, 1, 1)
        first = labels(first_dataset)
        second = labels(first_dataset)
        repeated = labels(make_dataset(training, 3, True, True, 42, 1, 1))
        other_seed = labels(make_dataset(training, 3, True, True, 7, 1, 1))
        self.assertEqual(repeated, first)
        self.assertNotEqual(second, first)
        self.assertNotEqual(other_seed, first)
        self.assertEqual(sorted(first), list(range(8)))
        self.assertEqual(len(first), 8)
        validation_dataset = make_dataset(validation, 2, True, False, 42, 1, 1)
        observed = labels(validation_dataset)
        self.assertEqual(observed, [record.class_id for record in validation])
        self.assertEqual(labels(validation_dataset), observed)
        self.assertEqual([len(batch[0]) for batch in validation_dataset], [2, 2, 1])
        train_names = dataset_type_names(first_dataset)
        val_names = dataset_type_names(validation_dataset)
        self.assertTrue(any("Shuffle" in name for name in train_names))
        self.assertFalse(any("Shuffle" in name for name in val_names))
        self.assertFalse(any("Cache" in name for name in train_names + val_names))

    def test_class_weights_use_only_the_supplied_training_ids(self) -> None:
        weights = compute_class_weights([0, 0, 1, 2, 2, 2], 3)
        self.assertAlmostEqual(weights[0], 1.0)
        self.assertAlmostEqual(weights[1], 2.0)
        self.assertAlmostEqual(weights[2], 2.0 / 3.0)
        with self.assertRaises(ValueError):
            compute_class_weights([0, 1], 3)


class MetricTests(unittest.TestCase):
    def test_metrics_match_independent_numpy(self) -> None:
        y_true = np.array(
            [
                [[0.20, 0.30], [0.80, 0.32], [0.50, 0.55], [0.30, 0.70], [0.70, 0.75]],
                [[0.10, 0.20], [0.90, 0.25], [0.40, 0.50], [0.25, 0.80], [0.75, 0.82]],
            ],
            dtype=np.float32,
        )
        y_pred = y_true + np.array([0.04, -0.03], dtype=np.float32)
        y_pred = y_pred.copy()
        y_pred[0, 0, 0] = -0.25
        scale = float(LANDMARK_NORMALIZATION_DIVISOR)
        true_px = y_true * scale
        pred_px = y_pred * scale
        self.assertLess(float(pred_px[0, 0, 0]), 0.0)
        point = np.linalg.norm(pred_px - true_px, axis=-1)
        expected = {
            "normalized_mse": float(np.mean((y_pred - y_true) ** 2)),
            "pixel_mse": float(np.mean((pred_px - true_px) ** 2)),
            "euclidean": float(np.mean(point)),
            "diagonal_nme": float(np.mean(np.mean(point, axis=1) / IMAGE_DIAGONAL_PIXELS)),
        }
        eyes = np.linalg.norm(true_px[:, 0, :] - true_px[:, 1, :], axis=-1)
        expected["interocular_nme"] = float(np.mean(np.mean(point, axis=1) / eyes))
        expected["near_zero"] = float(np.sum(eyes <= 1e-6))
        metrics = {
            "normalized_mse": NormalizedCoordinateMSE(),
            "pixel_mse": PixelCoordinateMSE(),
            "euclidean": MeanEuclideanLandmarkError(),
            "diagonal_nme": DiagonalNormalizedMeanError(),
            "interocular_nme": InterocularNormalizedMeanError(),
            "near_zero": NearZeroInterocularCount(),
        }
        for metric in metrics.values():
            metric.update_state(y_true, y_pred)
        for key, metric in metrics.items():
            np.testing.assert_allclose(float(metric.result().numpy()), expected[key], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            expected["pixel_mse"],
            expected["normalized_mse"] * scale * scale,
            rtol=1e-5,
        )
        self.assertAlmostEqual(IMAGE_DIAGONAL_PIXELS, 250.0 * math.sqrt(2.0))

    def test_near_zero_interocular_distance_is_counted_and_retained(self) -> None:
        y_true = np.zeros((2, 5, 2), dtype=np.float32)
        y_pred = np.zeros((2, 5, 2), dtype=np.float32)
        y_true[0, 0, 0] = 0.2
        y_true[0, 1, 0] = 0.2 + (1e-8 / float(LANDMARK_NORMALIZATION_DIVISOR))
        y_pred[0, 2, 1] = 0.1
        y_pred[1, 2, 1] = 0.2
        nme = InterocularNormalizedMeanError()
        count = NearZeroInterocularCount()
        nme.update_state(y_true, y_pred)
        count.update_state(y_true, y_pred)
        self.assertEqual(float(count.result().numpy()), 2.0)
        self.assertFalse(math.isfinite(float(nme.result().numpy())))


class TrainingStateTests(unittest.TestCase):
    def test_history_omits_metrics_that_were_not_logged(self) -> None:
        row = numeric_logs(
            {
                "loss": np.float32(1.5),
                "val_loss": 2.0,
                "face_recognition_top1_accuracy": 0.25,
            }
        )
        ordered = _ordered({**row, "epoch": 1, "epoch_seconds": 0.5}, HistoryWriter.preferred)
        self.assertNotIn("landmarks_loss", ordered)
        self.assertEqual(ordered["loss"], np.float32(1.5).item())
        self.assertEqual(list(ordered)[0], "epoch")

    def test_last_checkpoint_is_not_rewritten_after_epoch_end(self) -> None:
        keras.utils.set_random_seed(4)
        inputs = keras.Input(shape=(3,), name="image")
        outputs = keras.layers.Dense(4, activation="softmax", name="face_recognition")(inputs)
        model = keras.Model(inputs, outputs)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "last.weights.h5"
            callback = LastWeightsCheckpoint(path)
            callback.set_model(model)
            kernel = model.get_layer("face_recognition").kernel
            saved = kernel.numpy().copy()
            callback.on_epoch_end(0)
            before = path.read_bytes()
            kernel.assign_add(tf.ones_like(kernel))
            callback.on_train_end()
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(np.allclose(kernel.numpy(), saved))
            model.load_weights(path)
            np.testing.assert_allclose(kernel.numpy(), saved)

    def test_optimizer_restore_is_distinct_from_weights_only(self) -> None:
        generator = np.random.default_rng(0)
        features = generator.normal(size=(8, 3)).astype(np.float32)
        labels = np.arange(8, dtype=np.int32) % 4

        def build():
            keras.utils.set_random_seed(42)
            inputs = keras.Input(shape=(3,), name="image")
            outputs = keras.layers.Dense(4, activation="softmax", name="face_recognition")(inputs)
            model = keras.Model(inputs, outputs)
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-2),
                loss="sparse_categorical_crossentropy",
            )
            return model

        trained = build()
        trained.fit(features, labels, epochs=1, verbose=0)
        trained_state = optimizer_arrays(trained.optimizer)
        self.assertTrue(any(np.any(np.abs(np.asarray(array)) > 0) for array in trained_state))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "last.weights.h5"
            state = root / "optimizer_state.npz"
            trained.save_weights(weights)
            save_optimizer_state(trained.optimizer, state)
            weights_only = build()
            weights_only.load_weights(weights)
            ensure_optimizer_slots(weights_only)
            fresh_state = optimizer_arrays(weights_only.optimizer)
            self.assertEqual(len(fresh_state), len(trained_state))
            self.assertFalse(
                all(np.allclose(left, right) for left, right in zip(fresh_state, trained_state))
            )
            restored = build()
            restored.load_weights(weights)
            restore_optimizer_state(restored, state)
            for left, right in zip(optimizer_arrays(restored.optimizer), trained_state):
                np.testing.assert_allclose(left, right, atol=1e-6)
            self.assertEqual(len(load_optimizer_arrays(state)), len(trained_state))

    def test_completed_epochs_use_one_based_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "history.csv"
            path.write_text("epoch,loss\n1,0.5\n2,0.4\n", encoding="utf-8")
            self.assertEqual(completed_epochs(path), 2)
            self.assertEqual(completed_epochs(Path(temporary) / "missing.csv"), 0)

    def test_reloaded_single_input_does_not_warn(self) -> None:
        inputs = keras.Input(shape=(4,), name="image")
        outputs = keras.layers.Dense(3, name="face_recognition")(inputs)
        model = keras.Model(inputs, outputs)
        images = np.zeros((2, 4), dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiny.keras"
            model.save(path)
            loaded = keras.models.load_model(path)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                forward_outputs(loaded, images, training=False)
            structure = [item for item in caught if "structure of `inputs`" in str(item.message)]
            self.assertEqual(structure, [])


if __name__ == "__main__":
    unittest.main()
