
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

IMAGE_SIZE = 250
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)
LANDMARK_NORMALIZATION_DIVISOR = 249.0
LANDMARK_POINTS = 5
LANDMARK_COORDINATES = 2
IDENTITY_FEATURE_DIM = 512
LANDMARK_FEATURE_DIM = 128
FUSION_FEATURE_DIM = IDENTITY_FEATURE_DIM + LANDMARK_FEATURE_DIM
RECOGNITION_DROPOUT = 0.5
LANDMARK_DROPOUT = 0.5
IDENTITY_L2 = 1e-4
DEFAULT_RECOGNITION_LOSS_WEIGHT = 1.0
DEFAULT_LANDMARK_LOSS_WEIGHT = 1.0

VARIANTS = (
    "recognition_only",
    "independent_mtl",
    "fusion_mtl",
    "fusion_no_landmark_supervision",
)
POOLING_CHOICES = ("gap", "flatten")
WEIGHT_CHOICES = (None, "imagenet")


@dataclass
class ModelConfig:
    """Build and loss settings shared by the compared model variants."""

    variant: str
    num_classes: int
    recognition_weights: Optional[str] = None
    landmark_weights: Optional[str] = None
    recognition_pooling: str = "gap"
    freeze_recognition_except_last_n: Optional[int] = 10
    freeze_landmark_except_last_n: Optional[int] = None
    freeze_batch_norm: bool = False
    recognition_loss_weight: float = DEFAULT_RECOGNITION_LOSS_WEIGHT
    landmark_loss_weight: float = DEFAULT_LANDMARK_LOSS_WEIGHT
    class_weights: Optional[Tuple[float, ...]] = None
    input_shape: Tuple[int, int, int] = INPUT_SHAPE

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant: {self.variant}")
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int):
            raise ValueError("num_classes must be an integer")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if self.recognition_weights not in WEIGHT_CHOICES:
            raise ValueError("recognition weights must be 'imagenet' or None")
        if self.landmark_weights not in WEIGHT_CHOICES:
            raise ValueError("landmark weights must be 'imagenet' or None")
        if self.recognition_pooling not in POOLING_CHOICES:
            raise ValueError("recognition pooling must be 'gap' or 'flatten'")
        if tuple(self.input_shape) != INPUT_SHAPE:
            raise ValueError("input shape must be (250, 250, 3)")
        self._check_freeze("freeze_recognition_except_last_n", self.freeze_recognition_except_last_n)
        self._check_freeze("freeze_landmark_except_last_n", self.freeze_landmark_except_last_n)
        if self.recognition_loss_weight < 0 or self.landmark_loss_weight < 0:
            raise ValueError("loss weights must be non-negative")
        if self.variant == "fusion_no_landmark_supervision":
            # This ablation keeps the fusion capacity but removes landmark supervision.
            self.landmark_loss_weight = 0.0
        if self.class_weights is not None:
            weights = tuple(float(value) for value in self.class_weights)
            if len(weights) != self.num_classes:
                raise ValueError("class_weights length must equal num_classes")
            if any(value < 0 for value in weights):
                raise ValueError("class weights must be non-negative")
            self.class_weights = weights

    @staticmethod
    def _check_freeze(name: str, value: Optional[int]) -> None:
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer or None")

    @property
    def uses_landmark_branch(self) -> bool:
        return self.variant != "recognition_only"

    @property
    def uses_feature_fusion(self) -> bool:
        return self.variant in ("fusion_mtl", "fusion_no_landmark_supervision")
