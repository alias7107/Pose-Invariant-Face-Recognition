

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import tempfile
import warnings
from pathlib import Path

REVISION = Path(__file__).resolve().parent
REPO = REVISION.parent
sys.path.insert(0, str(REVISION))


class SmokeFailure(RuntimeError):
    """A failed smoke test that still carries the partial report."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the local training smoke test.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument(
        "--report",
        default=str(REVISION / "outputs" / "smoke_tests" / "training_smoke_report.json"),
    )
    return parser.parse_args(argv)


def _fractional(path: Path) -> bool:
    for token in path.read_text(encoding="utf-8").split():
        if not float(token).is_integer():
            return True
    return False


def _select(training, validation):
    rng = random.Random(42)
    originals = [
        record
        for record in training
        if record.source_root == "dataset" and record.image_relative.lower().endswith((".jpg", ".jpeg"))
    ]
    augmented = [
        record
        for record in training
        if record.source_root == "augmentation" and record.image_relative.lower().endswith(".png")
    ]
    rng.shuffle(originals)
    rng.shuffle(augmented)
    chosen = []
    identities = set()
    for record in originals:
        if record.identity in identities:
            continue
        chosen.append(record)
        identities.add(record.identity)
        if len(chosen) == 4:
            break
    augmented_chosen = []
    for record in augmented:
        if record.identity in identities:
            continue
        augmented_chosen.append(record)
        identities.add(record.identity)
        if len(augmented_chosen) == 4:
            break
    if not any(_fractional(Path(record.landmark_path)) for record in augmented_chosen):
        for record in augmented:
            if record.identity in identities:
                continue
            if _fractional(Path(record.landmark_path)):
                identities.discard(augmented_chosen[-1].identity)
                augmented_chosen[-1] = record
                identities.add(record.identity)
                break
    chosen.extend(augmented_chosen)
    if len(chosen) != 8 or len(identities) < 8:
        raise RuntimeError("could not select 8 training samples from 8 identities")
    if not any(_fractional(Path(record.landmark_path)) for record in chosen):
        raise RuntimeError("selected training samples have no fractional landmark coordinate")
    rng.shuffle(validation)
    held_out = []
    held_identities = set()
    for record in validation:
        if record.identity in held_identities:
            continue
        held_out.append(record)
        held_identities.add(record.identity)
        if len(held_out) == 4:
            break
    held_out.sort(key=lambda record: record.image_relative)
    if len(held_out) != 4:
        raise RuntimeError("could not select 4 validation samples")
    return chosen, held_out


def _write_subset(path: Path, records, validation: bool) -> None:
    if validation:
        fieldnames = ["relative_path", "identity", "landmark_relative_path", "class_id", "split"]
    else:
        fieldnames = ["source_root", "image_path", "landmark_path", "identity", "class_id"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            if validation:
                writer.writerow(
                    {
                        "relative_path": record.image_relative,
                        "identity": record.identity,
                        "landmark_relative_path": record.landmark_relative,
                        "class_id": record.class_id,
                        "split": "validation",
                    }
                )
            else:
                writer.writerow(
                    {
                        "source_root": record.source_root,
                        "image_path": record.image_relative,
                        "landmark_path": record.landmark_relative,
                        "identity": record.identity,
                        "class_id": record.class_id,
                    }
                )


def _labels(dataset):
    values = []
    for _image, targets in dataset:
        values.extend(int(item) for item in targets["face_recognition"].numpy().tolist())
    return values


def _channel_report(path: Path, decoded):
    import numpy as np
    from PIL import Image

    pil = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    values = decoded.astype(np.float32)
    return {
        "shape": list(int(dim) for dim in values.shape),
        "channel_spread": float(np.max(np.max(pil, axis=2) - np.min(pil, axis=2))),
        "rgb_max_abs_difference_from_pil": float(np.max(np.abs(pil - values))),
        "bgr_max_abs_difference_from_pil": float(np.max(np.abs(pil - values[..., ::-1]))),
        "rgb_mean_abs_difference_from_pil": float(np.mean(np.abs(pil - values))),
        "bgr_mean_abs_difference_from_pil": float(np.mean(np.abs(pil - values[..., ::-1]))),
        "max_value": float(values.max()),
    }


def _run(argv, recorded) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf

    import keras
    from data_pipeline import (
        dataset_type_names,
        decode_record,
        load_class_mapping,
        make_dataset,
        read_manifest,
    )
    from metrics import validation_top1_monitor
    from model_config import LANDMARK_NORMALIZATION_DIVISOR, VARIANTS
    from models.losses import normalize_landmarks
    from models.model_factory import pack_model_inputs
    from train import (
        frozen_backbone_variables,
        sha256_file,
        train,
    )
    from training_config import apply_overrides, load_training_config

    args = _parse_args(argv)
    dataset_root = Path(args.dataset_root)
    augmentation_root = REVISION / "outputs" / "augmentation"
    train_manifest = augmentation_root / "augmented_train.csv"
    validation_manifest = REVISION / "outputs" / "splits" / "validation.csv"
    class_mapping_path = REVISION / "outputs" / "splits" / "class_mapping.json"
    originals = {
        "augmented_train": train_manifest,
        "validation": validation_manifest,
        "class_mapping": class_mapping_path,
    }
    before = {name: sha256_file(path) for name, path in originals.items()}
    mapping = load_class_mapping(class_mapping_path)
    num_classes = len(mapping)
    training_records = read_manifest(train_manifest, dataset_root, augmentation_root, mapping)
    validation_records = read_manifest(validation_manifest, dataset_root, augmentation_root, mapping)
    selected_training, selected_validation = _select(training_records, validation_records)
    report = {
        "note": (
            "Smoke test only. Losses and accuracies check that training runs; "
            "they are not scientific recognition performance."
        ),
        "seed": 42,
        "batch_size": 2,
        "optimizer_steps_per_variant": 2,
        "weights": None,
        "num_classes": num_classes,
        "manifest_sha256_before": before,
        "selected_training": [
            {
                "identity": record.identity,
                "class_id": record.class_id,
                "source_root": record.source_root,
                "image_relative": record.image_relative,
            }
            for record in selected_training
        ],
        "selected_validation": [
            {"identity": record.identity, "class_id": record.class_id, "image_relative": record.image_relative}
            for record in selected_validation
        ],
        "variants": {},
        "issues": [],
    }
    if num_classes != 3893:
        raise SmokeFailure(
            f"class mapping has {num_classes} classes; the smoke test requires 3893",
            report,
        )

    data_problems = []
    channel_reports = {}
    fractional = False
    for record in selected_training + selected_validation:
        if not Path(record.image_path).is_file() or not Path(record.landmark_path).is_file():
            data_problems.append(f"missing file for {record.image_relative}")
            continue
        image, targets = decode_record(record, True)
        direct = tf.cast(
            tf.io.decode_image(tf.io.read_file(record.image_path), channels=3, expand_animations=False),
            tf.float32,
        )
        if not np.array_equal(image.numpy(), direct.numpy()):
            data_problems.append(f"pipeline decode differs from tf.io.decode_image for {record.image_relative}")
        if float(image.numpy().max()) <= 1.0:
            data_problems.append(f"image values look normalized for {record.image_relative}")
        raw = np.loadtxt(record.landmark_path, dtype=np.float64).reshape(5, 2)
        if np.any(raw < 0.0) or np.any(raw >= 250.0):
            data_problems.append(f"raw landmarks outside [0, 250) for {record.image_relative}")
        expected = normalize_landmarks(tf.constant(raw, tf.float32)).numpy()
        if not np.allclose(targets["landmarks"].numpy(), expected, atol=1e-6):
            data_problems.append(f"landmark normalization mismatch for {record.image_relative}")
        if int(targets["face_recognition"].numpy()) != record.class_id or record.class_id != mapping[record.identity]:
            data_problems.append(f"class id mismatch for {record.identity}")
        if np.any(np.abs(raw - np.rint(raw)) > 1e-6):
            fractional = True
        channel_reports[record.image_relative] = _channel_report(Path(record.image_path), image.numpy())
    if not fractional:
        data_problems.append("no fractional landmark coordinate was loaded")
    color_rgb_closer = False
    for relative_path, item in channel_reports.items():
        suffix = Path(relative_path).suffix.lower()
        if suffix == ".png" and item["rgb_max_abs_difference_from_pil"] != 0.0:
            data_problems.append(f"{relative_path} PNG decode does not match Pillow RGB")
        if suffix in {".jpg", ".jpeg"} and item["rgb_max_abs_difference_from_pil"] > 10.0:
            data_problems.append(f"{relative_path} JPEG decode is far from Pillow RGB")
        # Grayscale files keep equal RGB and BGR distances, so channel order is
        # decided on a color file. A swapped decoder is much farther from Pillow.
        if item["channel_spread"] >= 20.0 and item["rgb_mean_abs_difference_from_pil"] + 1.0 < item[
            "bgr_mean_abs_difference_from_pil"
        ]:
            color_rgb_closer = True
    if not color_rgb_closer:
        data_problems.append("no color image was closer to RGB than to BGR")
    report["data_checks"] = {
        "fractional_landmark_loaded": fractional,
        "channel_comparison": channel_reports,
        "problems": data_problems,
    }
    if data_problems:
        report["issues"].extend(data_problems)
        raise SmokeFailure("; ".join(data_problems), report)

    def collect_problems(payload):
        problems = []
        if payload["optimizer_iterations"] != 2:
            problems.append(f"optimizer iterations were {payload['optimizer_iterations']}")
        if not payload["trainable_weight_changed"]:
            problems.append("no expected trainable weight changed")
        if not payload["frozen_weights_unchanged"] or payload["frozen_variable_count"] < 1:
            problems.append("frozen backbone weights changed or none were frozen")
        if payload["checkpoint_roundtrip_max_abs_diff"] > 1e-6:
            problems.append("checkpoint round-trip changed weights")
        if not payload["best_and_last_checkpoints_exist"]:
            problems.append("best and last checkpoints were not both saved")
        for name in ("ModelCheckpoint", "EarlyStopping", "ReduceLROnPlateau"):
            if payload["callback_monitors"].get(name) != payload["primary_monitor"]:
                problems.append(f"{name} monitor is {payload['callback_monitors'].get(name)}")
        if payload["primary_monitor"] not in payload["logged_epoch"]:
            problems.append(f"{payload['primary_monitor']} was not logged")
        for key, value in payload["logged_epoch"].items():
            if key == "landmarks_interocular_near_zero_count" or key == "val_landmarks_interocular_near_zero_count":
                continue
            if isinstance(value, float) and not math.isfinite(value):
                problems.append(f"{key} is not finite")
        if payload["logged_epoch"].get("landmarks_interocular_near_zero_count", 0) != 0:
            problems.append("interocular denominator was near zero in this smoke batch")
        if payload["val_loss_accounting_abs_diff"] > 1e-3:
            problems.append(
                f"validation loss accounting differed by {payload['val_loss_accounting_abs_diff']}"
            )
        return problems

    with tempfile.TemporaryDirectory(prefix="pifr-training-smoke-") as temporary:
        temporary_path = Path(temporary)
        report["temporary_directory"] = str(temporary_path)
        subset_train = temporary_path / "train_subset.csv"
        subset_val = temporary_path / "validation_subset.csv"
        _write_subset(subset_train, selected_training, False)
        _write_subset(subset_val, selected_validation, True)
        reloaded_training = read_manifest(subset_train, dataset_root, augmentation_root, mapping)
        reloaded_validation = read_manifest(subset_val, dataset_root, augmentation_root, mapping)
        train_dataset = make_dataset(reloaded_training, 2, True, True, 42, "autotune", "autotune")
        val_dataset = make_dataset(reloaded_validation, 2, True, False, 42, "autotune", "autotune")
        if sorted(_labels(train_dataset)) != sorted(record.class_id for record in reloaded_training):
            raise SmokeFailure("shuffled training subset did not yield the selected class ids", report)
        if _labels(val_dataset) != [record.class_id for record in reloaded_validation]:
            raise SmokeFailure("validation subset order changed", report)
        names = dataset_type_names(train_dataset) + dataset_type_names(val_dataset)
        if any("Cache" in name for name in names):
            raise SmokeFailure(f"dataset pipeline caches decoded records: {names}", report)
        report["dataset_pipeline_types"] = {
            "training": dataset_type_names(train_dataset),
            "validation": dataset_type_names(val_dataset),
        }
        for variant in VARIANTS:
            print(f"smoke variant {variant}", flush=True)
            variant_dir = temporary_path / variant
            config = apply_overrides(
                load_training_config(REVISION / "configs" / f"{variant}.json"),
                {
                    "experiment_name": f"smoke_{variant}",
                    "dataset_root": str(dataset_root),
                    "augmentation_root": str(augmentation_root),
                    "train_manifest": str(subset_train),
                    "validation_manifest": str(subset_val),
                    "class_mapping": str(class_mapping_path),
                    "output_dir": str(variant_dir),
                    "recognition_weights": "none",
                    "landmark_weights": "none",
                    "allow_frozen_random_backbone": True,
                    "batch_size": 2,
                    "epochs": 1,
                    "max_train_steps": 2,
                    "max_validation_steps": 2,
                    "mixed_precision": False,
                    "class_weighting": False,
                    "seed": 42,
                    "num_classes": num_classes,
                },
            )
            if config.variant == "fusion_no_landmark_supervision" and config.landmark_loss_weight != 0.0:
                raise SmokeFailure("smoke ablation did not force landmark loss weight to zero", report)
            snapshots = {}

            def before_fit(model, snapshots=snapshots):
                frozen = frozen_backbone_variables(model)
                snapshots["frozen"] = [variable.numpy().copy() for variable in frozen]
                snapshots["dense"] = model.get_layer("recognition_dense").kernel.numpy().copy()
                snapshots["outputs"] = list(model.output_names)
                snapshots["input_shape"] = [None if dim is None else int(dim) for dim in model.input.shape]

            model = None
            result = None
            payload = None
            caught = None
            try:
                result = train(config, before_fit=before_fit)
                model = result["model"]
                history = result["history"]
                logged = {}
                for key, values in history.items():
                    value = values[-1]
                    if hasattr(value, "item"):
                        value = value.item()
                    logged[key] = float(value)
                frozen_now = [variable.numpy() for variable in frozen_backbone_variables(model)]
                frozen_delta = 0.0
                unchanged = len(frozen_now) == len(snapshots["frozen"]) and len(frozen_now) > 0
                for before_array, after_array in zip(snapshots["frozen"], frozen_now):
                    if before_array.shape != after_array.shape or not np.array_equal(before_array, after_array):
                        unchanged = False
                        frozen_delta = max(frozen_delta, float(np.max(np.abs(before_array - after_array))))
                dense = model.get_layer("recognition_dense").kernel.numpy()
                trainable_delta = float(np.max(np.abs(dense - snapshots["dense"])))
                kernel = model.get_layer("recognition_dense").kernel
                current = kernel.numpy().copy()
                probe = variant_dir / "probe.weights.h5"
                model.save_weights(probe)
                kernel.assign(current + 1.0)
                model.load_weights(probe)
                roundtrip = float(np.max(np.abs(kernel.numpy() - current)))
                best = variant_dir / "best.weights.h5"
                last = variant_dir / "last.weights.h5"
                regularization = float(
                    model.get_layer("recognition_dense").kernel_regularizer(
                        model.get_layer("recognition_dense").kernel
                    ).numpy()
                )
                check_dataset = make_dataset(
                    reloaded_validation,
                    2,
                    variant != "recognition_only",
                    False,
                    42,
                    1,
                    1,
                )
                batch_losses = []
                batch_landmarks = []
                for images, targets in check_dataset:
                    predictions = model(pack_model_inputs(model, images), training=False)
                    if not isinstance(predictions, dict):
                        predictions = {"face_recognition": predictions}
                    recognition = keras.losses.sparse_categorical_crossentropy(
                        targets["face_recognition"], predictions["face_recognition"]
                    )
                    batch_losses.append(float(tf.reduce_mean(recognition)))
                    if "landmarks" in targets:
                        landmark_error = tf.square(predictions["landmarks"] - targets["landmarks"])
                        batch_landmarks.append(float(tf.reduce_mean(landmark_error)))
                expected_val = (
                    sum(batch_losses) / len(batch_losses)
                ) * result["model_config"].recognition_loss_weight
                if batch_landmarks:
                    expected_val += (
                        sum(batch_landmarks) / len(batch_landmarks)
                    ) * result["model_config"].landmark_loss_weight
                expected_val += regularization
                payload = {
                    "logged_epoch": logged,
                    "optimizer_iterations": result["summary"]["optimizer_iterations"],
                    "trainable_weight_max_abs_delta": trainable_delta,
                    "trainable_weight_changed": trainable_delta > 0.0,
                    "frozen_variable_count": len(snapshots["frozen"]),
                    "frozen_weights_unchanged": unchanged,
                    "frozen_weight_max_abs_delta": frozen_delta,
                    "checkpoint_roundtrip_max_abs_diff": roundtrip,
                    "best_and_last_checkpoints_exist": best.is_file() and last.is_file() and best.resolve() != last.resolve(),
                    "best_weights_bytes": best.stat().st_size if best.is_file() else 0,
                    "last_weights_bytes": last.stat().st_size if last.is_file() else 0,
                    "callback_monitors": {
                        item["class"]: item["monitor"]
                        for item in result["summary"]["callbacks"]
                        if item["monitor"] is not None
                    },
                    "output_names": snapshots["outputs"],
                    "input_shape": snapshots["input_shape"],
                    "history_files": {
                        name: (variant_dir / name).is_file()
                        for name in (
                            "config.json",
                            "environment.json",
                            "history.csv",
                            "history.json",
                            "training_summary.json",
                            "model_summary.txt",
                            "epoch_times.csv",
                        )
                    },
                    "primary_monitor": result["summary"]["primary_monitor"],
                    "val_loss_accounting_abs_diff": abs(logged["val_loss"] - expected_val),
                    "landmark_loss_weight": result["model_config"].landmark_loss_weight,
                    "mixed_precision_policy": result["summary"]["mixed_precision_policy"],
                }
                history_row = json.loads((variant_dir / "history.json").read_text(encoding="utf-8"))["epochs"]
                payload["history_epoch"] = history_row[0]["epoch"] if history_row else None
                payload["history_learning_rate"] = history_row[0].get("learning_rate") if history_row else None
                payload["history_epoch_seconds"] = history_row[0].get("epoch_seconds") if history_row else None
                if variant == "recognition_only":
                    unexpected = [key for key in logged if key.startswith("landmarks_") or key.startswith("val_landmarks_")]
                    if unexpected:
                        payload.setdefault("problems", []).append(f"recognition_only logged {unexpected}")
                else:
                    for key in ("landmarks_loss", "landmarks_normalized_mse", "landmarks_mean_euclidean_pixels"):
                        if key not in logged:
                            payload.setdefault("problems", []).append(f"missing {key}")
                if snapshots["outputs"] != (
                    ["face_recognition"] if variant == "recognition_only" else ["face_recognition", "landmarks"]
                ):
                    payload.setdefault("problems", []).append(f"unexpected outputs {snapshots['outputs']}")
                if snapshots["input_shape"] != [None, 250, 250, 3]:
                    payload.setdefault("problems", []).append(f"unexpected input shape {snapshots['input_shape']}")
                expected_monitor = validation_top1_monitor(1 if variant == "recognition_only" else 2)
                if payload["primary_monitor"] != expected_monitor:
                    payload.setdefault("problems", []).append(
                        f"monitor {payload['primary_monitor']} did not match {expected_monitor}"
                    )
                payload["problems"] = collect_problems(payload) + payload.get("problems", [])
                if not all(payload["history_files"].values()):
                    payload["problems"].append("a required history file is missing")
                if payload["history_epoch"] != 1:
                    payload["problems"].append(f"history epoch was {payload['history_epoch']}")
                if payload["history_learning_rate"] is None or abs(payload["history_learning_rate"] - 1e-4) > 1e-8:
                    payload["problems"].append(f"logged learning rate was {payload['history_learning_rate']}")
                if not payload["history_epoch_seconds"] or payload["history_epoch_seconds"] <= 0:
                    payload["problems"].append("epoch duration was not recorded")
            except Exception as exc:
                caught = exc
            finally:
                model = None
                result = None
                snapshots.clear()
                keras.backend.clear_session()
                collected = gc.collect()
            if caught is not None:
                entry = payload if isinstance(payload, dict) else {}
                entry["error"] = f"{type(caught).__name__}: {caught}"
                report["variants"][variant] = entry
                report["issues"].append(f"{variant}: {caught}")
                raise SmokeFailure(f"{variant}: {caught}", report) from caught
            if payload is None:
                raise SmokeFailure(f"{variant} did not produce a result", report)
            payload["gc_collected_objects"] = int(collected)
            payload["memory_released"] = True
            for path in variant_dir.rglob("*"):
                if path.suffix in {".h5", ".npz", ".keras"} and path.is_file():
                    path.unlink()
            report["variants"][variant] = payload
            if payload["problems"]:
                report["issues"].extend(f"{variant}: {problem}" for problem in payload["problems"])
                raise SmokeFailure(f"{variant}: " + "; ".join(payload["problems"]), report)
        report["temporary_directory_removed"] = False
    report["temporary_directory_removed"] = not Path(temporary).exists()
    after = {name: sha256_file(path) for name, path in originals.items()}
    report["manifest_sha256_after"] = after
    report["manifests_unchanged"] = before == after
    if before != after:
        report["issues"].append("an input manifest changed during the smoke test")
        raise SmokeFailure("an input manifest changed during the smoke test", report)
    structure = [item for item in recorded if "structure of `inputs`" in item["message"]]
    if structure:
        report["issues"].append("Keras input-structure warning was emitted")
        raise SmokeFailure("Keras input-structure warning was emitted", report)
    report["normalization_divisor"] = LANDMARK_NORMALIZATION_DIVISOR
    return report


def _summarize_warnings(recorded):
    counts = {}
    for item in recorded:
        key = item["category"] + ": " + item["message"].splitlines()[0]
        counts[key] = counts.get(key, 0) + 1
    return [{"warning": key, "count": count} for key, count in sorted(counts.items())]


def main(argv=None) -> None:
    args = _parse_args(argv)
    recorded = []
    original_show = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        recorded.append(
            {
                "category": getattr(category, "__name__", str(category)),
                "message": str(message),
                "filename": str(filename),
                "lineno": lineno,
            }
        )
        original_show(message, category, filename, lineno, file, line)

    warnings.showwarning = show
    report = {
        "note": "Smoke test did not finish.",
        "issues": [],
        "variants": {},
    }
    try:
        report = _run(argv, recorded)
    except SmokeFailure as exc:
        report = exc.report
        message = f"{type(exc).__name__}: {exc}"
        if message not in report.get("issues", []):
            report.setdefault("issues", []).append(message)
        raise
    except Exception as exc:
        report["issues"] = list(report.get("issues", []))
        message = f"{type(exc).__name__}: {exc}"
        if message not in report["issues"]:
            report["issues"].append(message)
        raise
    finally:
        warnings.showwarning = original_show
        if report.get("temporary_directory"):
            report["temporary_directory_removed"] = not Path(report["temporary_directory"]).exists()
        report["warnings"] = _summarize_warnings(recorded)
        report["libressl_warning"] = any("LibreSSL" in item["warning"] for item in report["warnings"])
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
