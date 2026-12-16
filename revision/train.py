"""Training entry point for later cloud experiments.

Running this module with a full configuration starts training.

``--resume-mode weights`` loads the last weights and starts a new Adam
optimizer at the learning rate scheduled for the next epoch. Moments and the
iteration counter are not restored. ``--resume-mode optimizer`` additionally
restores ``optimizer_state.npz``. A missing or inconsistent optimizer file is
an error, not a silent weights-only restart.

``training_state.json`` records the historical best metric, callback counters,
completed epoch, and the learning rate for the next epoch. Resume restores
those values after Keras ``on_train_begin`` resets the callback objects.
Optimizer resume is not bit-exact: Python, NumPy, TensorFlow, and Keras random
generators are not restored, and neither is the ``tf.data`` shuffle iterator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

from data_pipeline import (
    class_count,
    compute_class_weights,
    load_class_mapping,
    make_dataset,
    read_manifest,
)
from metrics import validation_top1_monitor
from models.losses import compile_model
from models.model_factory import build_model
from training_config import (
    apply_overrides,
    load_training_config,
    repository_root,
    resolve_path,
    resolved_output_dir,
)

OPTIMIZER_STATE = "optimizer_state.npz"
BEST_WEIGHTS = "best.weights.h5"
LAST_WEIGHTS = "last.weights.h5"
TRAINING_STATE = "training_state.json"
TRAINING_STATE_VERSION = 1
RESUME_LIMITATION = (
    "Optimizer resume restores model weights, Adam moments, the iteration "
    "counter, the learning rate scheduled for the next epoch, and the "
    "ModelCheckpoint, EarlyStopping, and ReduceLROnPlateau counters. It does "
    "not restore Python, NumPy, TensorFlow, or Keras random number generators, "
    "and it does not restore the tf.data shuffle iterator. Continuation is "
    "not bit-exact."
)


def set_seed(seed: int) -> None:
    keras.utils.set_random_seed(int(seed))


def configure_precision(enabled: bool) -> str:
    policy = "mixed_float16" if enabled else "float32"
    keras.mixed_precision.set_global_policy(policy)
    return keras.mixed_precision.global_policy().name


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plain(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    return value


def numeric_logs(logs) -> dict:
    plain = {}
    if not logs:
        return plain
    for key, value in logs.items():
        value = _plain(value)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            plain[str(key)] = value
    return plain


def _write_json(path: Path, payload) -> None:
    """Replace a JSON file atomically on the same filesystem."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def as_float(value) -> float:
    value = _plain(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return float(value)


def _close(found, expected, abs_tol=1e-6) -> bool:
    return math.isclose(float(found), float(expected), rel_tol=1e-6, abs_tol=abs_tol)


def _weights_temp(path: Path) -> Path:
    name = path.name
    if not name.endswith(".weights.h5"):
        raise ValueError(f"weight checkpoints must end with .weights.h5, got {name}")
    stem = name[: -len(".weights.h5")]
    return path.with_name(f".{stem}.tmp.weights.h5")


@contextmanager
def atomic_weight_saves(model):
    """Make ``model.save_weights`` replace the destination after a full write."""

    original = model.save_weights

    def save_weights(filepath, *args, **kwargs):
        destination = Path(filepath)
        temporary = _weights_temp(destination)
        original(temporary, *args, **kwargs)
        os.replace(temporary, destination)

    model.save_weights = save_weights
    try:
        yield
    finally:
        model.save_weights = original


def _learning_rate(optimizer) -> float:
    learning_rate = optimizer.learning_rate
    if callable(learning_rate):
        learning_rate = learning_rate(optimizer.iterations)
    return float(np.asarray(learning_rate))


def frozen_backbone_variables(model: keras.Model):
    """Weights of backbone layers that the trainable policy turned off.

    Moving statistics of a trainable normalization layer are excluded because
    those statistics are expected to update.
    """

    variables = []
    for layer in model.layers:
        if not isinstance(layer, keras.Model):
            continue
        name = layer.name.lower()
        if "resnet" not in name and "efficientnet" not in name:
            continue
        for child in layer.layers:
            if isinstance(child, keras.layers.InputLayer) or child.trainable:
                continue
            variables.extend(child.weights)
    return variables


def optimizer_arrays(optimizer):
    """Return copies of the Adam variables, including moments and iterations."""

    if not getattr(optimizer, "built", False) or not optimizer.variables:
        raise RuntimeError("optimizer has no state to save; complete at least one step first")
    return [np.array(variable.numpy()) for variable in optimizer.variables]


def save_optimizer_state(optimizer, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.npz")
    if temporary.exists():
        temporary.unlink()
    np.savez(temporary, *optimizer_arrays(optimizer))
    os.replace(temporary, path)


def load_weights_without_optimizer(model, path: Path) -> None:
    """Load layer weights and leave Adam moments untouched when they exist."""

    optimizer = getattr(model, "optimizer", None)
    saved = None
    if optimizer is not None and getattr(optimizer, "built", False) and optimizer.variables:
        saved = optimizer_arrays(optimizer)
    if optimizer is None:
        model.load_weights(path)
    else:
        model.load_weights(path, objects_to_skip=[optimizer])
    if saved is not None:
        model.optimizer.set_weights(saved)


def snapshot_weights(model, path: Path):
    """Return layer weights stored in ``path`` without keeping them in ``model``."""

    current = [np.array(value) for value in model.get_weights()]
    load_weights_without_optimizer(model, path)
    captured = [np.array(value) for value in model.get_weights()]
    model.set_weights(current)
    return captured


def load_optimizer_arrays(path: Path):
    with np.load(path) as payload:
        keys = sorted(payload.files, key=lambda name: int(name.split("_")[1]))
        return [np.array(payload[key]) for key in keys]


def ensure_optimizer_slots(model: keras.Model) -> None:
    """Create Adam slots without applying an update."""

    variables = list(model.trainable_variables)
    if not variables:
        raise RuntimeError("model has no trainable variables")
    if not model.optimizer.built:
        model.optimizer.build(variables)


def restore_optimizer_state(model: keras.Model, path: Path) -> None:
    """Restore Adam moments and the iteration counter.

    This is distinct from ``load_weights``. The weights file does not contain
    optimizer slots.
    """

    saved = load_optimizer_arrays(path)
    ensure_optimizer_slots(model)
    current = optimizer_arrays(model.optimizer)
    if len(current) != len(saved):
        raise ValueError(
            f"optimizer state has {len(saved)} arrays but this optimizer has {len(current)}. "
            "Refusing to treat a weights-only checkpoint as an optimizer restore."
        )
    model.optimizer.set_weights(saved)


def completed_epochs(history_csv: Path) -> int:
    """Return the Keras ``initial_epoch`` implied by a 1-based history file."""

    if not history_csv.exists():
        return 0
    with history_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "epoch" not in rows[0]:
        return 0
    return max(int(float(row["epoch"])) for row in rows)


class EpochTimer(keras.callbacks.Callback):
    """Record the learning rate used for this epoch and its wall-clock duration.

    This is the rate before ``ReduceLROnPlateau`` changes it. The rate intended
    for the following epoch is recorded separately as ``learning_rate_next``.
    """

    role = "EpochTimer"

    def on_epoch_begin(self, epoch, logs=None):
        del epoch, logs
        self.started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        del epoch
        logs = logs if logs is not None else {}
        logs["epoch_seconds"] = time.perf_counter() - self.started
        logs["learning_rate"] = _learning_rate(self.model.optimizer)


class NextEpochLearningRate(keras.callbacks.Callback):
    """Record the Adam learning rate after learning-rate reduction."""

    role = "NextEpochLearningRate"

    def on_epoch_end(self, epoch, logs=None):
        del epoch
        logs = logs if logs is not None else {}
        logs["learning_rate_next"] = _learning_rate(self.model.optimizer)


class ExperimentCSVLogger(keras.callbacks.CSVLogger):
    """CSVLogger with epoch numbers starting at 1."""

    role = "ExperimentCSVLogger"

    def on_epoch_end(self, epoch, logs=None):
        super().on_epoch_end(epoch + 1, logs)


class RestoringModelCheckpoint(keras.callbacks.ModelCheckpoint):
    """Save best weights, starting from the historical best when resuming.

    Keras leaves ``initial_value_threshold`` in place across ``on_train_begin``.
    A resumed run therefore does not compare against negative infinity and does
    not replace ``best.weights.h5`` with a worse epoch.
    """

    role = "ModelCheckpoint"

    def __init__(self, filepath, monitor, restored, verbose):
        best = None
        self.best_epoch = None
        if restored is not None:
            best = float(restored["model_checkpoint"]["best"])
            self.best_epoch = int(restored["model_checkpoint"]["best_epoch"])
        super().__init__(
            filepath=str(filepath),
            monitor=monitor,
            verbose=verbose,
            save_best_only=True,
            save_weights_only=True,
            mode="max",
            initial_value_threshold=best,
        )

    def on_epoch_end(self, epoch, logs=None):
        before = as_float(self.best)
        with atomic_weight_saves(self.model):
            super().on_epoch_end(epoch, logs)
        if as_float(self.best) != before:
            self.best_epoch = int(epoch) + 1


class RestoringEarlyStopping(keras.callbacks.EarlyStopping):
    """Early stopping whose wait counter and best epoch survive ``on_train_begin``."""

    role = "EarlyStopping"

    def __init__(self, monitor, patience, min_delta, restored, best_weights_path, verbose):
        super().__init__(
            monitor=monitor,
            patience=patience,
            verbose=verbose,
            mode="max",
            min_delta=min_delta,
            restore_best_weights=True,
        )
        self.configured_min_delta = abs(float(min_delta))
        self._restored = None if restored is None else restored["early_stopping"]
        self.best_weights_path = None if best_weights_path is None else Path(best_weights_path)

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if self._restored is None:
            return
        self.wait = int(self._restored["wait"])
        self.best = float(self._restored["best"])
        self.best_epoch = int(self._restored["best_epoch"])
        self.stopped_epoch = 0
        if self.best_weights_path is not None and self.best_weights_path.is_file():
            # Keep a snapshot so the first resumed epoch does not replace the
            # historical best epoch with the weights currently in memory.
            self.best_weights = snapshot_weights(self.model, self.best_weights_path)


class RestoringReduceLROnPlateau(keras.callbacks.ReduceLROnPlateau):
    """Learning-rate schedule whose patience and cooldown survive ``on_train_begin``."""

    role = "ReduceLROnPlateau"

    def __init__(self, monitor, factor, patience, min_lr, min_delta, restored, verbose):
        super().__init__(
            monitor=monitor,
            mode="max",
            factor=factor,
            patience=patience,
            min_lr=min_lr,
            min_delta=min_delta,
            verbose=verbose,
        )
        self._restored = None if restored is None else restored["reduce_lr_on_plateau"]

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if self._restored is None:
            return
        self.best = float(self._restored["best"])
        self.wait = int(self._restored["wait"])
        self.cooldown_counter = int(self._restored["cooldown_counter"])


class LastWeightsCheckpoint(keras.callbacks.Callback):
    """Write ``last.weights.h5`` at epoch end only.

    The best weights are loaded in ``on_train_end``. This callback has no
    ``on_train_end`` save, so that reload cannot replace the last checkpoint.
    """

    role = "LastWeightsCheckpoint"

    def __init__(self, filepath):
        super().__init__()
        self.filepath = str(filepath)

    def on_epoch_end(self, epoch, logs=None):
        del epoch, logs
        with atomic_weight_saves(self.model):
            self.model.save_weights(self.filepath)


class OptimizerStateCheckpoint(keras.callbacks.Callback):
    """Persist Adam slots after the learning rate for the next epoch is set."""

    role = "OptimizerStateCheckpoint"

    def __init__(self, filepath):
        super().__init__()
        self.filepath = Path(filepath)

    def on_epoch_end(self, epoch, logs=None):
        del epoch, logs
        save_optimizer_state(self.model.optimizer, self.filepath)


class GlobalBestReloader(keras.callbacks.Callback):
    """Load ``best.weights.h5`` into memory after training.

    The load skips optimizer variables and does not write ``last.weights.h5``.
    The selected weights are therefore the best epoch of the whole experiment,
    including epochs from before a resume.
    """

    role = "GlobalBestReloader"

    def __init__(self, filepath):
        super().__init__()
        self.filepath = Path(filepath)

    def on_train_end(self, logs=None):
        del logs
        if self.filepath.is_file():
            load_weights_without_optimizer(self.model, self.filepath)


class HistoryWriter(keras.callbacks.Callback):
    """Write history.json and epoch_times.csv from the keys Keras actually logged."""

    role = "HistoryWriter"
    preferred = (
        "epoch",
        "learning_rate",
        "learning_rate_next",
        "epoch_seconds",
        "loss",
        "val_loss",
        "face_recognition_loss",
        "val_face_recognition_loss",
        "landmarks_loss",
        "val_landmarks_loss",
        "top1_accuracy",
        "val_top1_accuracy",
        "top5_accuracy",
        "val_top5_accuracy",
        "face_recognition_top1_accuracy",
        "val_face_recognition_top1_accuracy",
        "face_recognition_top5_accuracy",
        "val_face_recognition_top5_accuracy",
        "landmarks_normalized_mse",
        "val_landmarks_normalized_mse",
        "landmarks_pixel_mse",
        "val_landmarks_pixel_mse",
        "landmarks_mean_euclidean_pixels",
        "val_landmarks_mean_euclidean_pixels",
        "landmarks_diagonal_nme",
        "val_landmarks_diagonal_nme",
        "landmarks_interocular_nme",
        "val_landmarks_interocular_nme",
        "landmarks_interocular_near_zero_count",
        "val_landmarks_interocular_near_zero_count",
    )

    def __init__(self, json_path: Path, times_path: Path, append: bool):
        super().__init__()
        self.json_path = Path(json_path)
        self.times_path = Path(times_path)
        self.rows = []
        if append and self.json_path.exists():
            existing = json.loads(self.json_path.read_text(encoding="utf-8"))
            self.rows = list(existing.get("epochs", []))

    def on_epoch_end(self, epoch, logs=None):
        row = numeric_logs(logs)
        row["epoch"] = int(epoch) + 1
        self.rows.append(_ordered(row, self.preferred))
        self._flush()

    def _flush(self) -> None:
        _write_json(self.json_path, {"epochs": self.rows})
        with self.times_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "seconds"])
            writer.writeheader()
            for row in self.rows:
                if "epoch_seconds" not in row:
                    continue
                writer.writerow({"epoch": row["epoch"], "seconds": row["epoch_seconds"]})


def _ordered(row: dict, preferred) -> dict:
    ordered = {key: row[key] for key in preferred if key in row}
    for key in sorted(row):
        if key not in ordered:
            ordered[key] = row[key]
    return ordered


def _hardware() -> dict:
    devices = []
    for device in tf.config.list_physical_devices():
        devices.append({"type": device.device_type, "name": device.name})
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "devices": devices,
    }


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def resolve_experiment_paths(config, base=None):
    root = repository_root() if base is None else Path(base)
    if not str(config.dataset_root).strip():
        raise ValueError("dataset_root is required. Pass --dataset-root or set it in the config.")
    paths = {
        "dataset_root": resolve_path(config.dataset_root, root),
        "augmentation_root": resolve_path(config.augmentation_root, root),
        "train_manifest": resolve_path(config.train_manifest, root),
        "validation_manifest": resolve_path(config.validation_manifest, root),
        "class_mapping": resolve_path(config.class_mapping, root),
        "output_dir": resolved_output_dir(config, root),
    }
    for label in ("train_manifest", "validation_manifest"):
        if paths[label].name == "test.csv":
            raise ValueError("Refusing to use the test manifest.")
    for label in ("dataset_root", "augmentation_root", "train_manifest", "validation_manifest", "class_mapping"):
        if not paths[label].exists():
            raise FileNotFoundError(f"{label} does not exist: {paths[label]}")
    if _inside(paths["output_dir"], paths["dataset_root"]):
        raise ValueError("Refusing to write experiment outputs inside the dataset root.")
    return paths


class TrainingStateWriter(keras.callbacks.Callback):
    """Write ``training_state.json`` after the epoch's files and history exist."""

    role = "TrainingStateWriter"

    def __init__(self, output_dir, monitor, checkpoint, early, plateau):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.monitor = monitor
        self.checkpoint = checkpoint
        self.early = early
        self.plateau = plateau

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if "learning_rate" not in logs or "learning_rate_next" not in logs:
            raise RuntimeError(
                "learning_rate and learning_rate_next must be logged before training state is saved"
            )
        if self.checkpoint.best_epoch is None:
            raise RuntimeError("ModelCheckpoint has no best epoch to record")
        completed = int(epoch) + 1
        best_epoch = int(self.checkpoint.best_epoch)
        iterations = int(np.asarray(self.model.optimizer.iterations))
        payload = {
            "schema_version": TRAINING_STATE_VERSION,
            "documentation": (
                "Resume record for one experiment directory. "
                "model_checkpoint.best_epoch and files.best_weights.epoch are 1-based. "
                "early_stopping.best_epoch is 0-based because that is Keras EarlyStopping's index. "
                "early_stopping.best_epoch_number is the same epoch counted from 1. "
                "learning_rate_used is the Adam learning rate during the completed epoch. "
                "learning_rate_next is the learning rate after ReduceLROnPlateau and is the "
                "rate intended for the next epoch. "
                "Callback counters are restored after Keras on_train_begin resets them. "
                "files.*.sha256 binds best.weights.h5, last.weights.h5, and optimizer_state.npz "
                "to this record. Optimizer resume requires those hashes, history.csv, and "
                "history.json to describe the same completed epoch. "
                + RESUME_LIMITATION
            ),
            "completed_epochs": completed,
            "monitor": self.monitor,
            "monitor_mode": "max",
            "best_metric": as_float(self.checkpoint.best),
            "best_epoch": best_epoch,
            "learning_rate_used": as_float(logs["learning_rate"]),
            "learning_rate_next": as_float(logs["learning_rate_next"]),
            "optimizer_iterations": iterations,
            "bit_exact_continuation": False,
            "random_state_preserved": False,
            "limitation": RESUME_LIMITATION,
            "model_checkpoint": {
                "best": as_float(self.checkpoint.best),
                "best_epoch": best_epoch,
            },
            "early_stopping": {
                "best": as_float(self.early.best),
                "wait": int(self.early.wait),
                "best_epoch": int(self.early.best_epoch),
                "best_epoch_number": int(self.early.best_epoch) + 1,
                "patience": int(self.early.patience),
                "min_delta": float(self.early.configured_min_delta),
            },
            "reduce_lr_on_plateau": {
                "best": as_float(self.plateau.best),
                "wait": int(self.plateau.wait),
                "cooldown_counter": int(self.plateau.cooldown_counter),
                "patience": int(self.plateau.patience),
                "min_delta": float(self.plateau.min_delta),
                "cooldown": int(self.plateau.cooldown),
                "factor": float(self.plateau.factor),
            },
            "files": {
                "best_weights": {
                    "name": BEST_WEIGHTS,
                    "sha256": sha256_file(self.output_dir / BEST_WEIGHTS),
                    "epoch": best_epoch,
                },
                "last_weights": {
                    "name": LAST_WEIGHTS,
                    "sha256": sha256_file(self.output_dir / LAST_WEIGHTS),
                    "epoch": completed,
                },
                "optimizer_state": {
                    "name": OPTIMIZER_STATE,
                    "sha256": sha256_file(self.output_dir / OPTIMIZER_STATE),
                    "epoch": completed,
                },
            },
        }
        _write_json(self.output_dir / TRAINING_STATE, payload)


def build_callbacks(config, output_dir: Path, append_history: bool, monitor: str, restored=None, verbose=1):
    """Build epoch callbacks.

    ``ReduceLROnPlateau`` runs before the last weights and ``optimizer_state.npz``
    are written, so the saved Adam state contains the learning rate for the next
    epoch. ``learning_rate`` in the history is still the rate used by the epoch
    that just finished.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = RestoringModelCheckpoint(
        output_dir / BEST_WEIGHTS,
        monitor,
        restored,
        verbose,
    )
    plateau = RestoringReduceLROnPlateau(
        monitor,
        config.reduce_lr_factor,
        config.reduce_lr_patience,
        config.reduce_lr_min,
        config.reduce_lr_min_delta,
        restored,
        verbose,
    )
    early = RestoringEarlyStopping(
        monitor,
        config.early_stopping_patience,
        config.early_stopping_min_delta,
        restored,
        output_dir / BEST_WEIGHTS if restored is not None else None,
        verbose,
    )
    return [
        EpochTimer(),
        checkpoint,
        plateau,
        early,
        keras.callbacks.TerminateOnNaN(),
        NextEpochLearningRate(),
        LastWeightsCheckpoint(output_dir / LAST_WEIGHTS),
        OptimizerStateCheckpoint(output_dir / OPTIMIZER_STATE),
        ExperimentCSVLogger(str(output_dir / "history.csv"), append=append_history),
        HistoryWriter(
            output_dir / "history.json",
            output_dir / "epoch_times.csv",
            append=append_history,
        ),
        TrainingStateWriter(output_dir, monitor, checkpoint, early, plateau),
        GlobalBestReloader(output_dir / BEST_WEIGHTS),
    ]


def _best_epoch(rows, monitor):
    best_epoch = None
    best_value = None
    for row in rows:
        if monitor not in row:
            continue
        value = float(row[monitor])
        if best_value is None or value > best_value:
            best_value = value
            best_epoch = int(row["epoch"])
    return best_epoch, best_value


def directory_has_entries(path: Path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    if not path.is_dir():
        raise ValueError(f"experiment output path is not a directory: {path}")
    return any(path.iterdir())


def assert_output_directory_available(path: Path, resume_mode, overwrite: bool = False) -> None:
    """Refuse a fresh run in a directory that already holds experiment files.

    Resume is allowed to use an existing directory. ``overwrite`` allows a fresh
    run to replace files it writes, but this function never deletes anything.
    """

    path = Path(path)
    if resume_mode:
        if not path.exists():
            raise FileNotFoundError(
                f"Cannot resume because the experiment directory does not exist: {path}"
            )
        return
    if directory_has_entries(path) and not overwrite:
        raise FileExistsError(
            f"Refusing to start a fresh experiment in the non-empty directory {path}. "
            "Existing outputs were not deleted. Use a new output directory, pass "
            "--overwrite to start a fresh run here, or pass --resume-mode to continue."
        )


def read_training_state(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("training_state.json must be a JSON object")
    return payload


def resolve_resume_weights(output_dir: Path, resume_weights):
    if resume_weights:
        return resolve_path(resume_weights, repository_root())
    return Path(output_dir) / LAST_WEIGHTS


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _section(state: dict, name: str) -> dict:
    section = state.get(name)
    _require(isinstance(section, dict), f"training_state.json is missing {name}")
    return section


def _history_rows(path: Path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("epochs") if isinstance(payload, dict) else None
    _require(isinstance(rows, list) and len(rows) > 0, f"{path.name} has no epoch records")
    return rows


def _csv_rows(path: Path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    _require(len(rows) > 0, f"{path.name} has no epoch records")
    return rows


def replay_model_checkpoint(rows, monitor):
    best = float("-inf")
    best_epoch = None
    for row in rows:
        _require(monitor in row, f"history is missing {monitor} at epoch {row.get('epoch')}")
        current = float(row[monitor])
        if current > best:
            best = current
            best_epoch = int(row["epoch"])
    return {"best": best, "best_epoch": best_epoch}


def replay_early_stopping(rows, monitor, min_delta):
    """Replay Keras EarlyStopping for ``mode='max'`` and ``baseline=None``."""

    best = None
    best_epoch = 0
    wait = 0
    margin = abs(float(min_delta))
    for row in rows:
        current = float(row[monitor])
        epoch = int(row["epoch"]) - 1
        wait += 1
        if best is None or (current - margin) > best:
            best = current
            best_epoch = epoch
            wait = 0
    return {"best": best, "wait": wait, "best_epoch": best_epoch}


def replay_reduce_lr(rows, monitor, min_delta, patience, cooldown):
    """Replay Keras ReduceLROnPlateau for ``mode='max'``."""

    best = float("-inf")
    wait = 0
    cooldown_counter = 0
    margin = float(min_delta)
    patience = int(patience)
    cooldown = int(cooldown)
    for row in rows:
        current = float(row[monitor])
        if cooldown_counter > 0:
            cooldown_counter -= 1
            wait = 0
        if current > best + margin:
            best = current
            wait = 0
        elif cooldown_counter <= 0:
            wait += 1
            if wait >= patience:
                cooldown_counter = cooldown
                wait = 0
    return {"best": best, "wait": wait, "cooldown_counter": cooldown_counter}


def _contiguous_epochs(rows, label: str):
    epochs = [int(float(row["epoch"])) for row in rows]
    expected = list(range(1, len(epochs) + 1))
    _require(
        epochs == expected,
        f"Refusing to resume because {label} epochs are {epochs}, not {expected}.",
    )
    return epochs


def _require_close(label: str, found, expected, abs_tol=1e-5) -> None:
    _require(
        _close(found, expected, abs_tol=abs_tol),
        f"Refusing to resume because {label} is {found}, not {expected}.",
    )


def validate_resume(output_dir: Path, mode: str, weights_path: Path) -> dict:
    """Reject a resume whose history, weights, optimizer, and state disagree.

    The best checkpoint may belong to an earlier epoch than the last weights.
    The last weights, optimizer state, and completed-epoch counter must belong
    to the same epoch. A weights file from another epoch is refused.
    """

    output_dir = Path(output_dir)
    weights_path = Path(weights_path)
    state_path = output_dir / TRAINING_STATE
    _require(
        state_path.is_file(),
        "Refusing to resume because training_state.json is missing. "
        "Callback counters and the historical best metric cannot be restored, "
        "and existing outputs were not deleted.",
    )
    state = read_training_state(state_path)
    _require(
        state.get("schema_version") == TRAINING_STATE_VERSION,
        f"Refusing to resume because training_state.json schema_version is "
        f"{state.get('schema_version')}, not {TRAINING_STATE_VERSION}.",
    )
    _require(
        state.get("bit_exact_continuation") is False and state.get("random_state_preserved") is False,
        "Refusing to resume because training_state.json must record that random "
        "state is not preserved and continuation is not bit-exact.",
    )
    monitor = state.get("monitor")
    _require(isinstance(monitor, str) and monitor, "training_state.json is missing monitor")
    history_path = output_dir / "history.json"
    csv_path = output_dir / "history.csv"
    _require(history_path.is_file(), "Refusing to resume because history.json is missing.")
    _require(csv_path.is_file(), "Refusing to resume because history.csv is missing.")
    rows = _history_rows(history_path)
    csv_rows = _csv_rows(csv_path)
    epochs = _contiguous_epochs(rows, "history.json")
    csv_epochs = _contiguous_epochs(csv_rows, "history.csv")
    _require(
        epochs == csv_epochs,
        f"Refusing to resume because history.csv epochs {csv_epochs} do not match "
        f"history.json epochs {epochs}.",
    )
    completed = int(state.get("completed_epochs", -1))
    _require(
        completed == len(rows) == completed_epochs(csv_path),
        "Refusing to resume because training_state.json completed_epochs is "
        f"{state.get('completed_epochs')}, but the history contains {len(rows)} epochs.",
    )
    for json_row, csv_row in zip(rows, csv_rows):
        epoch = int(json_row["epoch"])
        _require(monitor in json_row, f"history.json is missing {monitor} at epoch {epoch}")
        _require(monitor in csv_row, f"history.csv is missing {monitor} at epoch {epoch}")
        _require_close(
            f"history.csv {monitor} at epoch {epoch}",
            csv_row[monitor],
            json_row[monitor],
        )
        for key in ("learning_rate", "learning_rate_next"):
            _require(key in json_row and key in csv_row, f"history is missing {key} at epoch {epoch}")
            _require_close(f"history.csv {key} at epoch {epoch}", csv_row[key], json_row[key], abs_tol=1e-8)
    checkpoint = replay_model_checkpoint(rows, monitor)
    recorded_checkpoint = _section(state, "model_checkpoint")
    _require_close("historical best metric", state.get("best_metric"), checkpoint["best"])
    _require(
        int(state.get("best_epoch", -1)) == checkpoint["best_epoch"],
        "Refusing to resume because the historical best epoch is "
        f"{state.get('best_epoch')}, but history.json selects epoch {checkpoint['best_epoch']}.",
    )
    _require_close("model checkpoint best", recorded_checkpoint.get("best"), checkpoint["best"])
    _require(
        int(recorded_checkpoint.get("best_epoch", -1)) == checkpoint["best_epoch"],
        "Refusing to resume because model_checkpoint.best_epoch is "
        f"{recorded_checkpoint.get('best_epoch')}, not epoch {checkpoint['best_epoch']}.",
    )
    early = _section(state, "early_stopping")
    replayed_early = replay_early_stopping(rows, monitor, early.get("min_delta", 0.0))
    _require_close("early stopping best", early.get("best"), replayed_early["best"])
    _require(
        int(early.get("wait", -1)) == replayed_early["wait"],
        "Refusing to resume because early stopping wait is "
        f"{early.get('wait')}, but replaying history produces {replayed_early['wait']}.",
    )
    _require(
        int(early.get("best_epoch", -2)) == replayed_early["best_epoch"],
        "Refusing to resume because early stopping best_epoch is "
        f"{early.get('best_epoch')}, not {replayed_early['best_epoch']}.",
    )
    _require(
        int(early.get("best_epoch_number", -1)) == int(early["best_epoch"]) + 1,
        "Refusing to resume because early_stopping.best_epoch_number does not match best_epoch.",
    )
    plateau = _section(state, "reduce_lr_on_plateau")
    replayed_plateau = replay_reduce_lr(
        rows,
        monitor,
        plateau.get("min_delta", 0.0),
        plateau.get("patience", 1),
        plateau.get("cooldown", 0),
    )
    _require_close("learning-rate plateau best", plateau.get("best"), replayed_plateau["best"])
    _require(
        int(plateau.get("wait", -1)) == replayed_plateau["wait"],
        "Refusing to resume because ReduceLROnPlateau wait is "
        f"{plateau.get('wait')}, but replaying history produces {replayed_plateau['wait']}.",
    )
    _require(
        int(plateau.get("cooldown_counter", -1)) == replayed_plateau["cooldown_counter"],
        "Refusing to resume because ReduceLROnPlateau cooldown_counter is "
        f"{plateau.get('cooldown_counter')}, not {replayed_plateau['cooldown_counter']}.",
    )
    last_row = rows[-1]
    _require_close(
        "learning_rate_used",
        state.get("learning_rate_used"),
        last_row["learning_rate"],
        abs_tol=1e-8,
    )
    _require_close(
        "learning_rate_next",
        state.get("learning_rate_next"),
        last_row["learning_rate_next"],
        abs_tol=1e-8,
    )
    files = _section(state, "files")
    expected_files = {
        "best_weights": (output_dir / BEST_WEIGHTS, checkpoint["best_epoch"]),
        "last_weights": (output_dir / LAST_WEIGHTS, completed),
        "optimizer_state": (output_dir / OPTIMIZER_STATE, completed),
    }
    for key, (path, epoch) in expected_files.items():
        record = files.get(key)
        _require(isinstance(record, dict), f"training_state.json is missing files.{key}")
        _require(
            int(record.get("epoch", -1)) == int(epoch),
            "Refusing to resume because "
            f"files.{key} records epoch {record.get('epoch')}, not epoch {epoch}. "
            "Checkpoints from different epochs were not mixed.",
        )
        if key == "optimizer_state" and mode != "optimizer":
            continue
        _require(
            path.is_file(),
            f"Refusing to resume because {path.name} is missing.",
        )
        _require(
            record.get("sha256") == sha256_file(path),
            "Refusing to resume because "
            f"{path.name} does not match the checkpoint recorded for epoch {epoch}. "
            "Checkpoints from different epochs were not mixed.",
        )
    _require(weights_path.is_file(), f"resume weights do not exist: {weights_path}")
    _require(
        sha256_file(weights_path) == files["last_weights"]["sha256"],
        "Refusing to resume because the requested weights are not last.weights.h5 "
        f"from epoch {completed}. Checkpoints from different epochs were not mixed.",
    )
    if mode == "optimizer":
        _require(
            isinstance(state.get("optimizer_iterations"), int)
            and not isinstance(state.get("optimizer_iterations"), bool)
            and int(state["optimizer_iterations"]) >= 1,
            "Refusing to resume because training_state.json has no optimizer iteration count.",
        )
    return state


def apply_resume(model, state: dict, output_dir: Path, mode: str, weights_path: Path) -> None:
    """Load a validated checkpoint and the learning rate scheduled for the next epoch."""

    load_weights_without_optimizer(model, weights_path)
    scheduled = float(state["learning_rate_next"])
    if mode == "weights":
        model.optimizer.learning_rate = scheduled
        return
    restore_optimizer_state(model, Path(output_dir) / OPTIMIZER_STATE)
    actual = _learning_rate(model.optimizer)
    _require(
        _close(actual, scheduled, abs_tol=1e-8),
        "Refusing to resume because the optimizer learning rate is "
        f"{actual}, but training_state.json schedules {scheduled} for the next epoch.",
    )
    iterations = int(np.asarray(model.optimizer.iterations))
    _require(
        iterations == int(state["optimizer_iterations"]),
        "Refusing to resume because the optimizer iteration counter is "
        f"{iterations}, but training_state.json records {state['optimizer_iterations']}.",
    )


def train(config, before_fit=None, overwrite=False):
    """Train one configured experiment and return the model plus the summary."""

    paths = resolve_experiment_paths(config)
    output_dir = paths["output_dir"]
    assert_output_directory_available(output_dir, config.resume_mode, overwrite)
    weights_path = None
    resume_state = None
    if config.resume_mode:
        weights_path = resolve_resume_weights(output_dir, config.resume_weights)
        resume_state = validate_resume(output_dir, config.resume_mode, weights_path)
    set_seed(config.seed)
    precision = configure_precision(config.mixed_precision)
    mapping = load_class_mapping(paths["class_mapping"])
    num_classes = class_count(mapping)
    if config.num_classes is not None and config.num_classes != num_classes:
        raise ValueError(
            f"config num_classes is {config.num_classes}, but the class mapping has {num_classes}"
        )
    training_records = read_manifest(
        paths["train_manifest"],
        paths["dataset_root"],
        paths["augmentation_root"],
        mapping,
    )
    validation_records = read_manifest(
        paths["validation_manifest"],
        paths["dataset_root"],
        paths["augmentation_root"],
        mapping,
    )
    class_weights = None
    if config.class_weighting:
        class_weights = compute_class_weights(
            [record.class_id for record in training_records],
            num_classes,
        )
    model_config = config.to_model_config(num_classes, class_weights)
    include_landmarks = model_config.uses_landmark_branch
    model = build_model(model_config)
    compile_model(model, model_config, learning_rate=config.learning_rate)
    monitor = validation_top1_monitor(len(model.output_names))
    training_dataset = make_dataset(
        training_records,
        config.batch_size,
        include_landmarks,
        shuffle=True,
        seed=config.seed,
        num_parallel_calls=config.num_parallel_calls,
        prefetch=config.prefetch,
    )
    validation_dataset = make_dataset(
        validation_records,
        config.batch_size,
        include_landmarks,
        shuffle=False,
        seed=config.seed,
        num_parallel_calls=config.num_parallel_calls,
        prefetch=config.prefetch,
    )
    initial_epoch = 0
    append_history = False
    resume = {
        "mode": None,
        "optimizer_state_restored": False,
        "weights_loaded": False,
        "initial_epoch": 0,
        "bit_exact_continuation": False,
        "random_state_preserved": False,
        "description": "New run. No weights or optimizer state were loaded.",
    }
    if resume_state is not None:
        if resume_state["monitor"] != monitor:
            raise ValueError(
                "Refusing to resume because training_state.json monitors "
                f"{resume_state['monitor']}, but this model logs {monitor}."
            )
        apply_resume(model, resume_state, output_dir, config.resume_mode, weights_path)
        initial_epoch = int(resume_state["completed_epochs"])
        append_history = True
        resume["weights_loaded"] = True
        resume["weights_path"] = str(weights_path)
        resume["initial_epoch"] = initial_epoch
        resume["best_epoch"] = int(resume_state["best_epoch"])
        resume["best_metric"] = float(resume_state["best_metric"])
        resume["learning_rate_next"] = float(resume_state["learning_rate_next"])
        resume["limitation"] = RESUME_LIMITATION
        if config.resume_mode == "weights":
            resume["mode"] = "weights"
            resume["description"] = (
                "Loaded the last-epoch weights and started a new Adam optimizer. "
                "Moments and the iteration counter were not restored. The learning "
                "rate was set to learning_rate_next from training_state.json. "
                + RESUME_LIMITATION
            )
        else:
            resume["mode"] = "optimizer"
            resume["optimizer_state_restored"] = True
            resume["optimizer_state"] = str(output_dir / OPTIMIZER_STATE)
            resume["description"] = (
                "Loaded the last-epoch weights and the saved Adam state, including "
                "moments, the iteration counter, and the learning rate scheduled for "
                "the next epoch. " + RESUME_LIMITATION
            )
    environment = _hardware()
    environment.update(
        {
            "seed": config.seed,
            "mixed_precision_policy": precision,
            "primary_monitor": monitor,
            "bit_exact_continuation": False,
            "manifest_sha256": {
                "train_manifest": sha256_file(paths["train_manifest"]),
                "validation_manifest": sha256_file(paths["validation_manifest"]),
                "class_mapping": sha256_file(paths["class_mapping"]),
            },
        }
    )
    saved_config = config.to_dict()
    saved_config["num_classes"] = num_classes
    saved_config["resolved_paths"] = {key: str(value) for key, value in paths.items()}
    saved_config["primary_monitor"] = monitor
    saved_config["landmark_loss_active"] = bool(include_landmarks and model_config.landmark_loss_weight > 0)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", saved_config)
    _write_json(output_dir / "environment.json", environment)
    summary_lines = []
    model.summary(print_fn=summary_lines.append, expand_nested=True, show_trainable=True)
    (output_dir / "model_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    callbacks = build_callbacks(
        config,
        output_dir,
        append_history,
        monitor,
        restored=resume_state,
    )
    if before_fit is not None:
        before_fit(model)
    fit_kwargs = {
        "validation_data": validation_dataset,
        "epochs": config.epochs,
        "initial_epoch": initial_epoch,
        "callbacks": callbacks,
        "verbose": 2,
    }
    if config.max_train_steps is not None:
        fit_kwargs["steps_per_epoch"] = int(config.max_train_steps)
    if config.max_validation_steps is not None:
        fit_kwargs["validation_steps"] = int(config.max_validation_steps)
    summary = {
        "variant": config.variant,
        "num_classes": num_classes,
        "seed": config.seed,
        "primary_monitor": monitor,
        "resume": resume,
        "weights_after_fit": (
            "After fit, best.weights.h5 is loaded into memory. That load does not "
            "write last.weights.h5, which remains the final epoch of the whole run."
        ),
        "bit_exact_continuation": False,
        "resume_limitation": RESUME_LIMITATION,
        "callbacks": [
            {
                "class": getattr(callback, "role", type(callback).__name__),
                "implementation": type(callback).__name__,
                "monitor": getattr(callback, "monitor", None),
            }
            for callback in callbacks
        ],
    }
    try:
        history = model.fit(training_dataset, **fit_kwargs)
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(output_dir / "training_summary.json", summary)
        raise
    best_path = output_dir / BEST_WEIGHTS
    if best_path.is_file():
        load_weights_without_optimizer(model, best_path)
    logged = {key: [_plain(value) for value in values] for key, values in history.history.items()}
    if monitor not in logged:
        available = sorted(logged)
        raise RuntimeError(
            f"primary monitor {monitor} was not logged. Available keys: {available}"
        )
    history_payload = json.loads((output_dir / "history.json").read_text(encoding="utf-8"))
    best_epoch, best_value = _best_epoch(history_payload["epochs"], monitor)
    iterations = None
    if getattr(model.optimizer, "built", False):
        iterations = int(np.asarray(model.optimizer.iterations))
    summary.update(
        {
            "epochs_logged": [int(row["epoch"]) for row in history_payload["epochs"]],
            "best_epoch": best_epoch,
            "best_val_top1_accuracy": best_value,
            "optimizer_iterations": iterations,
            "history_keys": sorted(logged),
            "mixed_precision_policy": precision,
        }
    )
    _write_json(output_dir / "training_summary.json", summary)
    return {
        "model": model,
        "history": logged,
        "summary": summary,
        "output_dir": output_dir,
        "model_config": model_config,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one pose-invariant face model.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root")
    parser.add_argument("--augmentation-root")
    parser.add_argument("--train-manifest")
    parser.add_argument("--validation-manifest")
    parser.add_argument("--class-mapping")
    parser.add_argument("--output-dir")
    parser.add_argument("--experiment-name")
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--recognition-weights")
    parser.add_argument("--landmark-weights")
    parser.add_argument("--recognition-loss-weight", type=float)
    parser.add_argument("--landmark-loss-weight", type=float)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--freeze-recognition-except-last-n")
    parser.add_argument("--freeze-landmark-except-last-n")
    parser.add_argument("--freeze-batch-norm", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--class-weighting", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--allow-frozen-random-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--max-validation-steps", type=int)
    parser.add_argument("--resume-mode", choices=["weights", "optimizer"])
    parser.add_argument("--resume-weights")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Allow a fresh run in an existing non-empty experiment directory. "
            "Does not delete existing files."
        ),
    )
    return parser


def main(argv=None) -> None:
    args = _parser().parse_args(argv)
    overrides = {
        "dataset_root": args.dataset_root,
        "augmentation_root": args.augmentation_root,
        "train_manifest": args.train_manifest,
        "validation_manifest": args.validation_manifest,
        "class_mapping": args.class_mapping,
        "output_dir": args.output_dir,
        "experiment_name": args.experiment_name,
        "variant": args.variant,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "recognition_weights": args.recognition_weights,
        "landmark_weights": args.landmark_weights,
        "recognition_loss_weight": args.recognition_loss_weight,
        "landmark_loss_weight": args.landmark_loss_weight,
        "early_stopping_patience": args.early_stopping_patience,
        "freeze_recognition_except_last_n": args.freeze_recognition_except_last_n,
        "freeze_landmark_except_last_n": args.freeze_landmark_except_last_n,
        "freeze_batch_norm": args.freeze_batch_norm,
        "class_weighting": args.class_weighting,
        "mixed_precision": args.mixed_precision,
        "allow_frozen_random_backbone": args.allow_frozen_random_backbone,
        "max_train_steps": args.max_train_steps,
        "max_validation_steps": args.max_validation_steps,
        "resume_mode": args.resume_mode,
        "resume_weights": args.resume_weights,
    }
    config = apply_overrides(load_training_config(args.config), overrides)
    train(config, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
