"""Resume regressions for checkpoint selection, learning rate, and directory protection."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ["KERAS_HOME"] = tempfile.mkdtemp(prefix="pifr-resume-test-")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import keras
import numpy as np

from train import (
    BEST_WEIGHTS,
    LAST_WEIGHTS,
    RESUME_LIMITATION,
    TRAINING_STATE,
    _learning_rate,
    apply_resume,
    assert_output_directory_available,
    build_callbacks,
    load_weights_without_optimizer,
    read_training_state,
    sha256_file,
    train,
    validate_resume,
)
from training_config import TrainingConfig

MONITOR = "val_top1_accuracy"


def _config(**kwargs) -> TrainingConfig:
    values = dict(
        experiment_name="resume",
        variant="recognition_only",
        recognition_weights="imagenet",
        landmark_weights="imagenet",
        learning_rate=1e-2,
        epochs=10,
        batch_size=2,
        early_stopping_patience=100,
        early_stopping_min_delta=0.0,
        reduce_lr_patience=100,
        reduce_lr_factor=0.5,
        reduce_lr_min_delta=0.0,
        reduce_lr_min=0.0,
    )
    values.update(kwargs)
    return TrainingConfig(**values)


def _tiny_model(learning_rate):
    keras.utils.set_random_seed(0)
    inputs = keras.Input(shape=(4,), name="image")
    outputs = keras.layers.Dense(3, activation="softmax", name="face_recognition")(inputs)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[keras.metrics.SparseTopKCategoricalAccuracy(k=1, name="top1_accuracy")],
    )
    return model


def _data():
    generator = np.random.default_rng(0)
    features = generator.normal(size=(4, 4)).astype(np.float32)
    labels = np.array([0, 1, 2, 0], dtype=np.int32)
    return features, labels


def _role(callbacks, name):
    for callback in callbacks:
        if getattr(callback, "role", None) == name:
            return callback
    raise AssertionError(name)


def _kernel(model):
    return model.get_layer("face_recognition").kernel.numpy().copy()


def _kernel_from(path, learning_rate):
    model = _tiny_model(learning_rate)
    load_weights_without_optimizer(model, path)
    values = _kernel(model)
    del model
    return values


class ScriptedValidationMetric(keras.callbacks.Callback):
    def __init__(self, values):
        super().__init__()
        self.values = [float(value) for value in values]
        self.index = 0

    def on_epoch_end(self, epoch, logs=None):
        del epoch
        if self.index >= len(self.values):
            raise AssertionError("scripted validation metric ran out of values")
        logs[MONITOR] = self.values[self.index]
        self.index += 1


class ResumeProbe(keras.callbacks.Callback):
    def __init__(self, checkpoint, early, plateau):
        super().__init__()
        self.checkpoint = checkpoint
        self.early = early
        self.plateau = plateau
        self.snapshot = None

    def on_epoch_begin(self, epoch, logs=None):
        del epoch, logs
        if self.snapshot is not None:
            return
        self.snapshot = {
            "checkpoint_best": float(self.checkpoint.best),
            "early_wait": int(self.early.wait),
            "early_best": None if self.early.best is None else float(self.early.best),
            "plateau_wait": int(self.plateau.wait),
            "plateau_best": float(self.plateau.best),
            "learning_rate": _learning_rate(self.model.optimizer),
        }


class ResumeRegressionTests(unittest.TestCase):
    def tearDown(self) -> None:
        keras.backend.clear_session()

    def _run(self, directory, values, config, initial_epoch=0, epochs=None, restored=None, learning_rate=None):
        learning_rate = config.learning_rate if learning_rate is None else learning_rate
        model = _tiny_model(learning_rate)
        if restored is not None:
            validate_resume(directory, "optimizer", directory / LAST_WEIGHTS)
            apply_resume(model, restored, directory, "optimizer", directory / LAST_WEIGHTS)
        built = build_callbacks(
            config,
            directory,
            append_history=restored is not None,
            monitor=MONITOR,
            restored=restored,
            verbose=0,
        )
        probe = ResumeProbe(
            _role(built, "ModelCheckpoint"),
            _role(built, "EarlyStopping"),
            _role(built, "ReduceLROnPlateau"),
        )
        features, labels = _data()
        history = model.fit(
            features,
            labels,
            validation_data=(features, labels),
            batch_size=2,
            epochs=config.epochs if epochs is None else epochs,
            initial_epoch=initial_epoch,
            shuffle=False,
            verbose=0,
            callbacks=[probe, ScriptedValidationMetric(values), *built],
        )
        return model, history, probe, read_training_state(directory / TRAINING_STATE)

    def test_historical_best_is_not_replaced_by_a_worse_resumed_epoch(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run(directory, [0.80, 0.70], config, epochs=2)
            best_hash = sha256_file(directory / BEST_WEIGHTS)
            best_kernel = _kernel_from(directory / BEST_WEIGHTS, config.learning_rate)
            iterations = read_training_state(directory / TRAINING_STATE)["optimizer_iterations"]
            model, _, probe, state = self._run(
                directory,
                [0.60],
                config,
                initial_epoch=2,
                epochs=3,
                restored=read_training_state(directory / TRAINING_STATE),
            )
            self.assertAlmostEqual(probe.snapshot["checkpoint_best"], 0.80)
            self.assertGreater(probe.snapshot["checkpoint_best"], 0.0)
            self.assertEqual(sha256_file(directory / BEST_WEIGHTS), best_hash)
            self.assertEqual(state["best_epoch"], 1)
            self.assertAlmostEqual(state["best_metric"], 0.80)
            np.testing.assert_allclose(_kernel(model), best_kernel)
            self.assertFalse(
                np.allclose(_kernel(model), _kernel_from(directory / LAST_WEIGHTS, config.learning_rate))
            )
            self.assertEqual(sha256_file(directory / LAST_WEIGHTS), state["files"]["last_weights"]["sha256"])
            self.assertEqual(int(np.asarray(model.optimizer.iterations)), iterations + 2)

    def test_better_resumed_epoch_replaces_historical_best(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run(directory, [0.80, 0.70], config, epochs=2)
            previous = _kernel_from(directory / BEST_WEIGHTS, config.learning_rate)
            previous_hash = sha256_file(directory / BEST_WEIGHTS)
            model, _, _, state = self._run(
                directory,
                [0.85],
                config,
                initial_epoch=2,
                epochs=3,
                restored=read_training_state(directory / TRAINING_STATE),
            )
            self.assertEqual(state["best_epoch"], 3)
            self.assertAlmostEqual(state["best_metric"], 0.85)
            self.assertNotEqual(sha256_file(directory / BEST_WEIGHTS), previous_hash)
            updated = _kernel_from(directory / BEST_WEIGHTS, config.learning_rate)
            self.assertFalse(np.allclose(previous, updated))
            np.testing.assert_allclose(_kernel(model), updated)

    def test_learning_rate_reduction_survives_optimizer_resume(self) -> None:
        config = _config(learning_rate=1e-4, reduce_lr_patience=1)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run(directory, [0.80, 0.70], config, epochs=2)
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            epoch_two = history["epochs"][1]
            self.assertAlmostEqual(epoch_two["learning_rate"], 1e-4, delta=1e-8)
            self.assertAlmostEqual(epoch_two["learning_rate_next"], 5e-5, delta=1e-8)
            self.assertGreater(abs(epoch_two["learning_rate"] - epoch_two["learning_rate_next"]), 1e-6)
            roles = [
                getattr(callback, "role", type(callback).__name__)
                for callback in build_callbacks(config, directory / "unused", False, MONITOR, verbose=0)
            ]
            self.assertLess(roles.index("ReduceLROnPlateau"), roles.index("NextEpochLearningRate"))
            self.assertLess(roles.index("NextEpochLearningRate"), roles.index("OptimizerStateCheckpoint"))
            state = read_training_state(directory / TRAINING_STATE)
            model = _tiny_model(config.learning_rate)
            apply_resume(model, state, directory, "optimizer", directory / LAST_WEIGHTS)
            restored_rate = _learning_rate(model.optimizer)
            self.assertAlmostEqual(restored_rate, 5e-5, delta=1e-8)
            _, _, probe, resumed = self._run(
                directory,
                [0.60],
                config,
                initial_epoch=2,
                epochs=3,
                restored=state,
            )
            self.assertAlmostEqual(probe.snapshot["learning_rate"], 5e-5, delta=1e-8)
            self.assertAlmostEqual(resumed["learning_rate_used"], 5e-5, delta=1e-8)

    def test_early_stopping_patience_survives_resume(self) -> None:
        config = _config(early_stopping_patience=2, reduce_lr_patience=100)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run(directory, [0.80, 0.70], config, epochs=2)
            model, history, probe, state = self._run(
                directory,
                [0.60, 0.50, 0.40],
                config,
                initial_epoch=2,
                epochs=6,
                restored=read_training_state(directory / TRAINING_STATE),
            )
            del model
            self.assertEqual(probe.snapshot["early_wait"], 1)
            self.assertAlmostEqual(probe.snapshot["early_best"], 0.80)
            self.assertEqual(len(history.history["loss"]), 1)
            self.assertEqual(state["completed_epochs"], 3)
            self.assertEqual(state["early_stopping"]["wait"], 2)
            self.assertEqual(state["early_stopping"]["best_epoch"], 0)
            self.assertEqual(state["early_stopping"]["best_epoch_number"], 1)
            self.assertAlmostEqual(state["best_metric"], 0.80)

    def test_reduce_lr_patience_survives_resume(self) -> None:
        config = _config(learning_rate=1e-4, reduce_lr_patience=2, early_stopping_patience=100)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run(directory, [0.80, 0.70], config, epochs=2)
            _, _, probe, state = self._run(
                directory,
                [0.60],
                config,
                initial_epoch=2,
                epochs=3,
                restored=read_training_state(directory / TRAINING_STATE),
            )
            self.assertEqual(probe.snapshot["plateau_wait"], 1)
            self.assertAlmostEqual(probe.snapshot["plateau_best"], 0.80)
            self.assertAlmostEqual(probe.snapshot["checkpoint_best"], 0.80)
            self.assertAlmostEqual(state["learning_rate_used"], 1e-4, delta=1e-8)
            self.assertAlmostEqual(state["learning_rate_next"], 5e-5, delta=1e-8)

    def test_last_and_best_weights_remain_distinct(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, _, _, state = self._run(directory, [0.80, 0.70], config, epochs=2)
            best = directory / BEST_WEIGHTS
            last = directory / LAST_WEIGHTS
            self.assertNotEqual(best.resolve(), last.resolve())
            self.assertEqual(state["files"]["best_weights"]["epoch"], 1)
            self.assertEqual(state["files"]["last_weights"]["epoch"], 2)
            best_kernel = _kernel_from(best, config.learning_rate)
            last_kernel = _kernel_from(last, config.learning_rate)
            self.assertFalse(np.allclose(best_kernel, last_kernel))
            np.testing.assert_allclose(_kernel(model), best_kernel)
            self.assertFalse(np.allclose(_kernel(model), last_kernel))
            self.assertEqual(sha256_file(last), state["files"]["last_weights"]["sha256"])

    def test_inconsistent_checkpoint_epochs_are_rejected(self) -> None:
        config = _config(learning_rate=1e-4, reduce_lr_patience=1)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run(directory, [0.80, 0.70], config, epochs=2)
            state_path = directory / TRAINING_STATE
            history_path = directory / "history.json"
            original_state = state_path.read_text(encoding="utf-8")
            original_history = history_path.read_text(encoding="utf-8")
            last = directory / LAST_WEIGHTS
            validate_resume(directory, "optimizer", last)

            with self.assertRaises(ValueError) as mixed:
                validate_resume(directory, "optimizer", directory / BEST_WEIGHTS)
            self.assertIn("were not mixed", str(mixed.exception))

            state = json.loads(original_state)
            state["completed_epochs"] = 1
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(ValueError) as completed:
                validate_resume(directory, "optimizer", last)
            self.assertIn("completed_epochs", str(completed.exception))

            state_path.write_text(original_state, encoding="utf-8")
            state = json.loads(original_state)
            state["files"]["optimizer_state"]["epoch"] = 1
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(ValueError) as optimizer_epoch:
                validate_resume(directory, "optimizer", last)
            self.assertIn("epoch", str(optimizer_epoch.exception))

            state_path.write_text(original_state, encoding="utf-8")
            state = json.loads(original_state)
            state["files"]["last_weights"]["sha256"] = "0" * 64
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(ValueError) as digest:
                validate_resume(directory, "optimizer", last)
            self.assertIn("were not mixed", str(digest.exception))

            state_path.write_text(original_state, encoding="utf-8")
            history = json.loads(original_history)
            history["epochs"][1]["epoch"] = 9
            history_path.write_text(json.dumps(history), encoding="utf-8")
            with self.assertRaises(ValueError) as history_epoch:
                validate_resume(directory, "optimizer", last)
            self.assertIn("epoch", str(history_epoch.exception))
            history_path.write_text(original_history, encoding="utf-8")
            validate_resume(directory, "optimizer", last)

    def test_existing_experiment_directory_is_protected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "images"
            dataset.mkdir()
            augmentation = root / "augmentation"
            augmentation.mkdir()
            mapping = root / "class_mapping.json"
            mapping.write_text(json.dumps({"person": 0, "other": 1}), encoding="utf-8")
            (root / "train.csv").write_text("header\n", encoding="utf-8")
            (root / "validation.csv").write_text("header\n", encoding="utf-8")
            output = root / "experiment"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            config = TrainingConfig(
                experiment_name="protect",
                variant="recognition_only",
                recognition_weights="imagenet",
                landmark_weights="imagenet",
                dataset_root=str(dataset),
                augmentation_root=str(augmentation),
                train_manifest=str(root / "train.csv"),
                validation_manifest=str(root / "validation.csv"),
                class_mapping=str(mapping),
                output_dir=str(output),
            )
            with self.assertRaises(FileExistsError):
                train(config)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
            self.assertFalse((output / "config.json").exists())

            with self.assertRaises(ValueError):
                train(config, overwrite=True)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
            self.assertFalse((output / "config.json").exists())

            config.resume_mode = "optimizer"
            with self.assertRaises(ValueError) as resumed:
                train(config)
            self.assertIn("training_state.json", str(resumed.exception))
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(output.iterdir()), [marker])

    def test_fresh_run_records_callback_state(self) -> None:
        config = _config(learning_rate=1e-4)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            missing = directory / "missing"
            empty = directory / "empty"
            empty.mkdir()
            assert_output_directory_available(missing, None, False)
            assert_output_directory_available(empty, None, False)
            model, _, _, state = self._run(empty, [0.40], config, epochs=1)
            del model
            self.assertFalse(state["bit_exact_continuation"])
            self.assertFalse(state["random_state_preserved"])
            self.assertIn("shuffle", state["limitation"])
            self.assertIn("not bit-exact", RESUME_LIMITATION)
            self.assertEqual(state["completed_epochs"], 1)
            self.assertEqual(state["best_epoch"], 1)
            self.assertAlmostEqual(state["best_metric"], 0.40)
            self.assertAlmostEqual(state["learning_rate_used"], 1e-4, delta=1e-8)
            self.assertAlmostEqual(state["learning_rate_next"], 1e-4, delta=1e-8)
            for name in (
                TRAINING_STATE,
                BEST_WEIGHTS,
                LAST_WEIGHTS,
                "optimizer_state.npz",
                "history.json",
                "history.csv",
                "epoch_times.csv",
            ):
                self.assertTrue((empty / name).is_file(), name)
            with self.assertRaises(FileExistsError):
                assert_output_directory_available(empty, None, False)
            self.assertTrue((empty / TRAINING_STATE).is_file())


if __name__ == "__main__":
    unittest.main()
