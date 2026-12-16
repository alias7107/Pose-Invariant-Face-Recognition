#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

os_environ_ready = False

def _prepare_environment() -> None:
    global os_environ_ready
    if os_environ_ready:
        return
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os_environ_ready = True


_prepare_environment()

import keras
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_config import VARIANTS, ModelConfig
from models.backbones import is_batch_normalization
from models.model_factory import build_model, measure_task_gradients, nested_backbone

REVISION_ROOT = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect revised face-model architectures.")
    parser.add_argument(
        "--class-mapping",
        type=Path,
        default=REVISION_ROOT / "outputs" / "splits" / "class_mapping.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REVISION_ROOT / "outputs" / "models",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def load_num_classes(path: Path) -> int:
    mapping = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"class mapping is empty or not an object: {path}")
    try:
        identifiers = sorted(int(value) for value in mapping.values())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"class mapping contains a non-integer id: {path}") from exc
    if identifiers != list(range(len(identifiers))):
        raise ValueError("class ids are not contiguous integers starting at 0")
    return len(identifiers)


def _parameter_count(variables) -> int:
    return int(sum(int(tf.size(variable)) for variable in variables))


def _shape(value) -> list:
    return [None if dimension is None else int(dimension) for dimension in value]


def _trainability(backbone: keras.Model) -> dict:
    return {
        "frozen_layers": sum(not layer.trainable for layer in backbone.layers),
        "trainable_layers": sum(bool(layer.trainable) for layer in backbone.layers),
        "total_layers": len(backbone.layers),
        "frozen_batch_norm_layers": sum(
            (not layer.trainable) and is_batch_normalization(layer) for layer in backbone.layers
        ),
        "trainable_parameters": _parameter_count(backbone.trainable_weights),
        "non_trainable_parameters": _parameter_count(backbone.non_trainable_weights),
    }


def _feature_dimensions(model: keras.Model) -> dict:
    dimensions = {
        "identity_features": int(model.get_layer("identity_features").output.shape[-1])
    }
    if any(layer.name == "landmark_features" for layer in model.layers):
        dimensions["landmark_features"] = int(model.get_layer("landmark_features").output.shape[-1])
    if any(layer.name == "landmark_guided_fusion" for layer in model.layers):
        dimensions["landmark_guided_fusion"] = int(
            model.get_layer("landmark_guided_fusion").output.shape[-1]
        )
    return dimensions


def _summary_text(model: keras.Model) -> str:
    lines = []
    model.summary(print_fn=lines.append, expand_nested=True, line_length=120, show_trainable=True)
    return "\n".join(lines) + "\n"


def inspect_variant(variant: str, num_classes: int, seed: int) -> tuple[dict, str, dict]:
    keras.utils.set_random_seed(seed)
    config = ModelConfig(
        variant=variant,
        num_classes=num_classes,
        recognition_weights=None,
        landmark_weights=None,
    )
    model = build_model(config)
    total = int(model.count_params())
    trainable = _parameter_count(model.trainable_weights)
    non_trainable = _parameter_count(model.non_trainable_weights)
    if trainable + non_trainable != total:
        raise RuntimeError(
            f"{variant} parameter counts do not add up: "
            f"{trainable} + {non_trainable} != {total}"
        )
    names = list(model.output_names)
    model_outputs = model.output
    if isinstance(model_outputs, dict):
        named_outputs = model_outputs
    elif isinstance(model_outputs, (list, tuple)):
        named_outputs = {name: tensor for name, tensor in zip(names, model_outputs)}
    else:
        named_outputs = {names[0]: model_outputs}
    outputs = {name: _shape(tensor.shape) for name, tensor in named_outputs.items()}
    record = {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": non_trainable,
        "float32_weight_bytes": total * 4,
        "input_shape": _shape(model.input_shape),
        "output_shapes": outputs,
        "backbone_initialization": {
            "recognition": config.recognition_weights,
            "landmark": config.landmark_weights if config.uses_landmark_branch else None,
        },
        "frozen_layer_counts": {
            "resnet50_backbone": _trainability(nested_backbone(model, "resnet"))
        },
        "feature_dimensions": _feature_dimensions(model),
        "recognition_pooling": config.recognition_pooling,
        "freeze_batch_norm": config.freeze_batch_norm,
        "freeze_recognition_except_last_n": config.freeze_recognition_except_last_n,
        "freeze_landmark_except_last_n": config.freeze_landmark_except_last_n,
        "loss_weights": {
            "face_recognition": config.recognition_loss_weight,
        },
    }
    if config.uses_landmark_branch:
        record["frozen_layer_counts"]["efficientnetv2b0_backbone"] = _trainability(
            nested_backbone(model, "efficientnet")
        )
        record["loss_weights"]["landmarks"] = config.landmark_loss_weight
    summary = _summary_text(model)
    gradients = measure_task_gradients(model, num_classes=num_classes, batch_size=2, seed=seed)
    return record, summary, gradients


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    num_classes = load_num_classes(args.class_mapping.expanduser().resolve(strict=False))
    output = args.output.expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=True)
    architecture = {
        "class_mapping": str(args.class_mapping.expanduser().resolve(strict=False)),
        "keras": keras.__version__,
        "loss_weight_note": (
            "Recognition and landmark weights of 1.0 are provisional smoke-test "
            "defaults, not tuned experimental hyperparameters. "
            "fusion_no_landmark_supervision sets the landmark weight to 0."
        ),
        "num_classes": num_classes,
        "preprocessing": {
            "efficientnetv2b0": "include_preprocessing=True with raw RGB float32 values in [0, 255]",
            "resnet50": "keras.applications.resnet50.preprocess_input inside ResNet50Preprocess",
        },
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "tensorflow": tf.__version__,
        "variants": {},
        "weights": None,
    }
    gradients = {}
    for variant in VARIANTS:
        print(f"building {variant}", file=sys.stderr, flush=True)
        record, summary, gradient_report = inspect_variant(variant, num_classes, args.seed)
        architecture["variants"][variant] = record
        gradients[variant] = gradient_report
        (output / f"{variant}_summary.txt").write_text(summary, encoding="utf-8")
        print(
            f"{variant}: total={record['total_parameters']} "
            f"trainable={record['trainable_parameters']} "
            f"non_trainable={record['non_trainable_parameters']}",
            file=sys.stderr,
            flush=True,
        )
        keras.backend.clear_session()
        gc.collect()
    _write_json(output / "architecture_summary.json", architecture)
    _write_json(output / "gradient_verification.json", gradients)
    print(f"Inspection written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
