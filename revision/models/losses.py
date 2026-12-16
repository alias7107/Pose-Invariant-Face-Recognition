"""Recognition and landmark losses, plus landmark coordinate conversions.
"""

from __future__ import annotations

from typing import Optional, Sequence

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import tensorflow as tf

from model_config import LANDMARK_NORMALIZATION_DIVISOR, ModelConfig


def normalize_landmarks(landmarks):
    """Map pixel coordinates to the regression target range."""

    coordinates = tf.cast(landmarks, tf.float32)
    return coordinates / tf.constant(LANDMARK_NORMALIZATION_DIVISOR, dtype=tf.float32)


def denormalize_landmarks(landmarks):
    """Map normalized regression outputs back to pixel coordinates.

    Values outside the image are preserved. Evaluation code can then report
    the real error instead of a clipped one.
    """

    coordinates = tf.cast(landmarks, tf.float32)
    return coordinates * tf.constant(LANDMARK_NORMALIZATION_DIVISOR, dtype=tf.float32)


def landmark_pixel_error(y_true_pixels, y_pred_normalized):
    """Pixel-space residual of a normalized prediction. No clipping is applied."""

    return denormalize_landmarks(y_pred_normalized) - tf.cast(y_true_pixels, tf.float32)


@keras.saving.register_keras_serializable(package="pifr")
class WeightedSparseCategoricalCrossentropy(keras.losses.Loss):
    """Sparse categorical cross-entropy with one weight per class."""

    def __init__(
        self,
        class_weight: Sequence[float],
        name: str = "weighted_recognition_crossentropy",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.class_weight = tuple(float(value) for value in class_weight)

    def call(self, y_true, y_pred):
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        weights = tf.constant(self.class_weight, dtype=y_pred.dtype)
        sample_weight = tf.gather(weights, labels)
        losses = keras.losses.sparse_categorical_crossentropy(labels, y_pred)
        return losses * sample_weight

    def get_config(self):
        config = super().get_config()
        config.update({"class_weight": list(self.class_weight)})
        return config


def make_recognition_loss(class_weights: Optional[Sequence[float]] = None) -> keras.losses.Loss:
    if class_weights is None:
        return keras.losses.SparseCategoricalCrossentropy(name="recognition_crossentropy")
    return WeightedSparseCategoricalCrossentropy(class_weights)


def make_landmark_loss() -> keras.losses.Loss:
    return keras.losses.MeanSquaredError(name="landmark_mse")


def compile_model(
    model: keras.Model,
    config: ModelConfig,
    learning_rate: float = 1e-4,
) -> keras.Model:
    """Compile with separately logged losses and the training metrics.

    The caller supplies the learning rate. The provisional training default is
    1e-4 and is not a tuned hyperparameter.
    """

    from metrics import landmark_metrics, recognition_metrics

    losses = {"face_recognition": make_recognition_loss(config.class_weights)}
    loss_weights = {"face_recognition": float(config.recognition_loss_weight)}
    metrics = {"face_recognition": recognition_metrics()}
    if config.uses_landmark_branch:
        losses["landmarks"] = make_landmark_loss()
        loss_weights["landmarks"] = float(config.landmark_loss_weight)
        metrics["landmarks"] = landmark_metrics()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics,
    )
    return model
