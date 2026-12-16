"""Cloud GPU preflight for fusion_mtl.

Run this on the Linux GPU instance after the archive has been extracted to
/workspace/pifr_data. It loads ImageNet weights, builds the training
configuration, and runs one small forward pass. It does not train and it does
not read the test split.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CLOUD_DIR = Path(__file__).resolve().parent
REVISION = CLOUD_DIR.parent
REPOSITORY = REVISION.parent
if str(REVISION) not in sys.path:
    sys.path.insert(0, str(REVISION))
if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the fusion_mtl cloud preflight.")
    parser.add_argument("--data-root", type=Path, default=Path("/workspace/pifr_data"))
    parser.add_argument("--config", type=Path, default=REVISION / "configs" / "fusion_mtl.json")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("/workspace/experiments/preflight/preflight_report.json"),
    )
    return parser.parse_args(argv)


def require_linux() -> None:
    if sys.platform != "linux":
        raise SystemExit("preflight.py is for the Linux NVIDIA instance and was not started.")


def refuse_test_split(data_root: Path) -> None:
    for path in data_root.rglob("*"):
        if path.name == "test.csv":
            raise SystemExit(f"Refusing to continue because {path} is present. It was not opened.")


def parameter_count(variables) -> int:
    import tensorflow as tf

    return int(sum(int(tf.size(variable)) for variable in variables))


def weight_cache(home: Path) -> dict:
    matches = {"resnet50": [], "efficientnetv2": []}
    roots = [home, home / "models", Path.home() / ".keras", Path.home() / ".keras" / "models"]
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            name = path.name.lower()
            for key in matches:
                if key in name:
                    matches[key].append({"path": str(path), "bytes": path.stat().st_size})
    return matches


def shapes(value) -> list:
    return [int(dimension) for dimension in value.shape]


def preflight(args) -> dict:
    require_linux()
    os.environ.setdefault("KERAS_HOME", "/workspace/cache/keras")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    keras_home = Path(os.environ["KERAS_HOME"])
    keras_home.mkdir(parents=True, exist_ok=True)

    from check_gpu import initialize

    gpu_report = initialize()

    import tensorflow as tf

    from data_pipeline import class_count, load_class_mapping, make_dataset, read_manifest
    from models.model_factory import build_model, forward_outputs
    from training_config import apply_overrides, load_training_config

    data_root = Path(args.data_root)
    required = [
        data_root / "originals",
        data_root / "augmentation",
        data_root / "manifests" / "augmented_train.csv",
        data_root / "manifests" / "validation.csv",
        data_root / "manifests" / "class_mapping.json",
        data_root / "dataset_info.json",
        data_root / "checksums.sha256",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("Extracted dataset is incomplete: " + ", ".join(missing))
    refuse_test_split(data_root)

    info = json.loads((data_root / "dataset_info.json").read_text(encoding="utf-8"))
    if info.get("test_split_included") is not False:
        raise SystemExit("dataset_info.json does not say the test split is excluded.")
    mapping = load_class_mapping(data_root / "manifests" / "class_mapping.json")
    recorded_classes = info.get("counts", {}).get("class_count")
    if class_count(mapping) != recorded_classes:
        raise SystemExit(
            f"class mapping has {class_count(mapping)} classes; dataset_info says {recorded_classes}."
        )

    config = apply_overrides(
        load_training_config(args.config),
        {
            "dataset_root": str(data_root / "originals"),
            "augmentation_root": str(data_root / "augmentation"),
            "train_manifest": str(data_root / "manifests" / "augmented_train.csv"),
            "validation_manifest": str(data_root / "manifests" / "validation.csv"),
            "class_mapping": str(data_root / "manifests" / "class_mapping.json"),
        },
    )
    if config.variant != "fusion_mtl":
        raise SystemExit(f"preflight expects fusion_mtl, found {config.variant}.")
    if config.recognition_weights != "imagenet" or config.landmark_weights != "imagenet":
        raise SystemExit("preflight expects ImageNet weights for both backbones.")

    training = read_manifest(
        data_root / "manifests" / "augmented_train.csv",
        data_root / "originals",
        data_root / "augmentation",
        mapping,
    )
    validation = read_manifest(
        data_root / "manifests" / "validation.csv",
        data_root / "originals",
        data_root / "augmentation",
        mapping,
    )
    counts = info.get("counts", {})
    if len(training) != counts.get("training_records"):
        raise SystemExit(
            f"training records are {len(training)}; dataset_info says {counts.get('training_records')}."
        )
    if len(validation) != counts.get("validation_records"):
        raise SystemExit(
            f"validation records are {len(validation)}; dataset_info says {counts.get('validation_records')}."
        )
    original = sum(record.source_root == "dataset" for record in training)
    augmented = sum(record.source_root == "augmentation" for record in training)
    if original != counts.get("original_training_images") or augmented != counts.get("augmented_training_images"):
        raise SystemExit("training source counts do not match dataset_info.json.")
    for record in training + validation:
        if not Path(record.image_path).is_file() or not Path(record.landmark_path).is_file():
            raise SystemExit(f"missing extracted file for {record.image_relative}")

    model = build_model(config.to_model_config(class_count(mapping)))
    cache = weight_cache(keras_home)
    if not any(item["bytes"] > 1_000_000 for item in cache["resnet50"]):
        raise SystemExit("ResNet50 ImageNet weights were not found in the Keras cache.")
    if not any(item["bytes"] > 1_000_000 for item in cache["efficientnetv2"]):
        raise SystemExit("EfficientNetV2 ImageNet weights were not found in the Keras cache.")

    dataset = make_dataset(
        training,
        batch_size=2,
        include_landmarks=True,
        shuffle=False,
        seed=42,
        num_parallel_calls=1,
        prefetch=1,
    )
    images, _targets = next(iter(dataset))
    outputs = forward_outputs(model, images, training=False)
    logits = outputs["face_recognition"]
    landmarks = outputs["landmarks"]
    finite = bool(
        tf.reduce_all(tf.math.is_finite(logits)) and tf.reduce_all(tf.math.is_finite(landmarks))
    )
    logit_shape = shapes(logits)
    landmark_shape = shapes(landmarks)
    batch = int(images.shape[0])
    if not finite:
        raise SystemExit("fusion_mtl produced a non-finite output.")
    if logit_shape != [batch, class_count(mapping)] or landmark_shape != [batch, 5, 2]:
        raise SystemExit(
            f"unexpected output shapes: face_recognition {logit_shape}, landmarks {landmark_shape}."
        )
    total_parameters = int(model.count_params())
    trainable_parameters = parameter_count(model.trainable_weights)
    non_trainable_parameters = parameter_count(model.non_trainable_weights)
    if trainable_parameters + non_trainable_parameters != total_parameters:
        raise SystemExit(
            "trainable and non-trainable parameter counts do not add up to "
            f"{total_parameters}."
        )
    try:
        memory = tf.config.experimental.get_memory_info("GPU:0")
        memory_report = {"current_bytes": int(memory["current"]), "peak_bytes": int(memory["peak"])}
    except Exception as exc:
        memory_report = {"error": str(exc)}
    return {
        "passed": True,
        "variant": config.variant,
        "recognition_weights": config.recognition_weights,
        "landmark_weights": config.landmark_weights,
        "freeze_recognition_except_last_n": config.freeze_recognition_except_last_n,
        "freeze_landmark_except_last_n": config.freeze_landmark_except_last_n,
        "freeze_batch_norm": config.freeze_batch_norm,
        "counts": {
            "original_training_images": original,
            "augmented_training_images": augmented,
            "training_records": len(training),
            "validation_records": len(validation),
            "class_count": class_count(mapping),
        },
        "batch_size": batch,
        "output_shapes": {"face_recognition": logit_shape, "landmarks": landmark_shape},
        "finite_outputs": finite,
        "parameters": {
            "total": total_parameters,
            "trainable": trainable_parameters,
            "non_trainable": non_trainable_parameters,
        },
        "keras_weight_cache": cache,
        "gpu_memory": memory_report,
        "gpu": {
            "tensorflow": gpu_report.get("tensorflow"),
            "keras": gpu_report.get("keras"),
            "physical_gpus": gpu_report.get("physical_gpus"),
            "matmul_device": gpu_report.get("matmul", {}).get("device"),
            "nvidia_smi": gpu_report.get("nvidia_smi"),
        },
        "test_manifest_opened": False,
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    report = preflight(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"report {args.report}")


if __name__ == "__main__":
    main()
