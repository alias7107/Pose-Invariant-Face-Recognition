
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

from model_config import VARIANTS, ModelConfig

PROVISIONAL_NOTE = (
    "Provisional settings for later experiments. "
    "They are not selected final hyperparameters."
)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _optional_text(value):
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "none", "null"}:
        return None
    return text


def _weights(value, label: str):
    text = _optional_text(value)
    if text is None:
        return None
    if text != "imagenet":
        raise ValueError(f"{label} must be 'imagenet' or null")
    return text


def _optional_int(value, label: str):
    if value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"}):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{label} must be a non-negative integer or null")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a non-negative integer or null") from exc
    if number < 0:
        raise ValueError(f"{label} must be a non-negative integer or null")
    return number


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{label} must be a positive integer")
    number = int(value)
    if number < 1:
        raise ValueError(f"{label} must be a positive integer")
    return number


def _nonnegative_float(value, label: str) -> float:
    number = float(value)
    if number < 0:
        raise ValueError(f"{label} must be non-negative")
    return number


def _bool(value, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes"}:
            return True
        if text in {"0", "false", "no"}:
            return False
    raise ValueError(f"{label} must be a boolean")


def _parallel(value, label: str):
    if value is None or (isinstance(value, str) and value.strip().lower() in {"", "autotune"}):
        return "autotune"
    return _positive_int(value, label)


@dataclass
class TrainingConfig:
    """One experiment, including data paths and provisional optimizer settings."""

    experiment_name: str
    variant: str
    seed: int = 42
    batch_size: int = 32
    epochs: int = 40
    learning_rate: float = 1e-4
    optimizer: str = "adam"
    recognition_weights: Optional[str] = "imagenet"
    landmark_weights: Optional[str] = "imagenet"
    recognition_pooling: str = "gap"
    recognition_loss_weight: float = 1.0
    landmark_loss_weight: float = 1.0
    early_stopping_patience: int = 7
    early_stopping_min_delta: float = 0.0
    reduce_lr_factor: float = 0.5
    reduce_lr_patience: int = 2
    reduce_lr_min: float = 1e-7
    reduce_lr_min_delta: float = 0.0
    freeze_recognition_except_last_n: Optional[int] = 10
    freeze_landmark_except_last_n: Optional[int] = None
    freeze_batch_norm: bool = True
    class_weighting: bool = False
    mixed_precision: bool = False
    allow_frozen_random_backbone: bool = False
    dataset_root: str = ""
    augmentation_root: str = "revision/outputs/augmentation"
    train_manifest: str = "revision/outputs/augmentation/augmented_train.csv"
    validation_manifest: str = "revision/outputs/splits/validation.csv"
    class_mapping: str = "revision/outputs/splits/class_mapping.json"
    output_dir: str = ""
    num_parallel_calls: object = "autotune"
    prefetch: object = "autotune"
    max_train_steps: Optional[int] = None
    max_validation_steps: Optional[int] = None
    resume_mode: Optional[str] = None
    resume_weights: Optional[str] = None
    num_classes: Optional[int] = None
    notes: str = PROVISIONAL_NOTE

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant: {self.variant}")
        if not str(self.experiment_name).strip():
            raise ValueError("experiment_name is required")
        if isinstance(self.seed, bool):
            raise ValueError("seed must be a non-negative integer")
        try:
            self.seed = int(self.seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("seed must be a non-negative integer") from exc
        if self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.batch_size = _positive_int(self.batch_size, "batch_size")
        self.epochs = _positive_int(self.epochs, "epochs")
        self.learning_rate = float(self.learning_rate)
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if str(self.optimizer).strip().lower() != "adam":
            raise ValueError("optimizer must be adam")
        self.optimizer = "adam"
        self.recognition_weights = _weights(self.recognition_weights, "recognition_weights")
        self.landmark_weights = _weights(self.landmark_weights, "landmark_weights")
        if self.recognition_pooling not in {"gap", "flatten"}:
            raise ValueError("recognition_pooling must be 'gap' or 'flatten'")
        self.recognition_loss_weight = _nonnegative_float(
            self.recognition_loss_weight, "recognition_loss_weight"
        )
        self.landmark_loss_weight = _nonnegative_float(
            self.landmark_loss_weight, "landmark_loss_weight"
        )
        if self.variant == "fusion_no_landmark_supervision":
            self.landmark_loss_weight = 0.0
        self.early_stopping_patience = _positive_int(
            self.early_stopping_patience, "early_stopping_patience"
        )
        self.early_stopping_min_delta = _nonnegative_float(
            self.early_stopping_min_delta, "early_stopping_min_delta"
        )
        self.reduce_lr_factor = float(self.reduce_lr_factor)
        if not 0.0 < self.reduce_lr_factor < 1.0:
            raise ValueError("reduce_lr_factor must be between 0 and 1")
        self.reduce_lr_patience = _positive_int(self.reduce_lr_patience, "reduce_lr_patience")
        self.reduce_lr_min = float(self.reduce_lr_min)
        if self.reduce_lr_min < 0:
            raise ValueError("reduce_lr_min must be non-negative")
        self.reduce_lr_min_delta = _nonnegative_float(
            self.reduce_lr_min_delta, "reduce_lr_min_delta"
        )
        self.freeze_recognition_except_last_n = _optional_int(
            self.freeze_recognition_except_last_n, "freeze_recognition_except_last_n"
        )
        self.freeze_landmark_except_last_n = _optional_int(
            self.freeze_landmark_except_last_n, "freeze_landmark_except_last_n"
        )
        self.freeze_batch_norm = _bool(self.freeze_batch_norm, "freeze_batch_norm")
        self.class_weighting = _bool(self.class_weighting, "class_weighting")
        self.mixed_precision = _bool(self.mixed_precision, "mixed_precision")
        self.allow_frozen_random_backbone = _bool(
            self.allow_frozen_random_backbone, "allow_frozen_random_backbone"
        )
        self.num_parallel_calls = _parallel(self.num_parallel_calls, "num_parallel_calls")
        self.prefetch = _parallel(self.prefetch, "prefetch")
        if self.max_train_steps is not None:
            self.max_train_steps = _positive_int(self.max_train_steps, "max_train_steps")
        if self.max_validation_steps is not None:
            self.max_validation_steps = _positive_int(
                self.max_validation_steps, "max_validation_steps"
            )
        self.resume_mode = _optional_text(self.resume_mode)
        if self.resume_mode is not None:
            self.resume_mode = self.resume_mode.lower()
            if self.resume_mode not in {"weights", "optimizer"}:
                raise ValueError("resume_mode must be 'weights', 'optimizer', or null")
        self.resume_weights = _optional_text(self.resume_weights)
        if self.num_classes is not None:
            self.num_classes = _positive_int(self.num_classes, "num_classes")
            if self.num_classes < 2:
                raise ValueError("num_classes must be at least 2")
        self.dataset_root = str(self.dataset_root or "")
        self.augmentation_root = str(self.augmentation_root)
        self.train_manifest = str(self.train_manifest)
        self.validation_manifest = str(self.validation_manifest)
        self.class_mapping = str(self.class_mapping)
        self.output_dir = str(self.output_dir or "")
        self.experiment_name = str(self.experiment_name)
        self.notes = str(self.notes)
        self.validate_frozen_random_backbones()

    def validate_frozen_random_backbones(self) -> None:
        """Reject frozen prefixes on backbones that have no pretrained weights.

        Random initialization with every layer trainable is allowed. Freezing
        batch normalization of a random backbone is also rejected. Smoke tests
        set ``allow_frozen_random_backbone`` when they intentionally use
        ``weights=None`` with the normal freeze policy.
        """

        if self.allow_frozen_random_backbone:
            return
        branches = [
            ("recognition", self.recognition_weights, self.freeze_recognition_except_last_n)
        ]
        if self.variant != "recognition_only":
            branches.append(
                ("landmark", self.landmark_weights, self.freeze_landmark_except_last_n)
            )
        for name, weights, freeze_last_n in branches:
            if weights is None and (freeze_last_n is not None or self.freeze_batch_norm):
                raise ValueError(
                    f"Refusing to freeze the randomly initialized {name} backbone. "
                    "Use imagenet weights, leave that backbone fully trainable with "
                    "batch normalization unfrozen, or set allow_frozen_random_backbone "
                    "for a smoke test."
                )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_model_config(self, num_classes: int, class_weights=None) -> ModelConfig:
        self.validate_frozen_random_backbones()
        return ModelConfig(
            variant=self.variant,
            num_classes=int(num_classes),
            recognition_weights=self.recognition_weights,
            landmark_weights=self.landmark_weights,
            recognition_pooling=self.recognition_pooling,
            freeze_recognition_except_last_n=self.freeze_recognition_except_last_n,
            freeze_landmark_except_last_n=self.freeze_landmark_except_last_n,
            freeze_batch_norm=self.freeze_batch_norm,
            recognition_loss_weight=self.recognition_loss_weight,
            landmark_loss_weight=self.landmark_loss_weight,
            class_weights=class_weights,
        )


def load_training_config(path: Path) -> TrainingConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("training config must be a JSON object")
    known = {item.name for item in fields(TrainingConfig)}
    unknown = sorted(set(payload) - known)
    if unknown:
        raise ValueError(f"unknown config fields: {unknown}")
    return TrainingConfig(**payload)


def apply_overrides(config: TrainingConfig, overrides: dict) -> TrainingConfig:
    """Return a validated copy with only the supplied keys replaced."""

    data = config.to_dict()
    known = set(data)
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(f"unknown config overrides: {unknown}")
    for key, value in overrides.items():
        if value is not None:
            data[key] = value
    return TrainingConfig(**data)


def resolved_output_dir(config: TrainingConfig, base: Optional[Path] = None) -> Path:
    root = repository_root() if base is None else base
    if config.output_dir.strip():
        return resolve_path(config.output_dir, root)
    return (root / "revision" / "outputs" / "experiments" / config.experiment_name).resolve()
