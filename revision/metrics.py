
from __future__ import annotations

import math

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import tensorflow as tf

from model_config import IMAGE_SIZE
from models.losses import denormalize_landmarks

def validation_top1_monitor(output_count: int) -> str:
    """Return the validation top-1 key Keras actually writes.

    A single-output model logs ``val_top1_accuracy``. A multi-output model
    prefixes the metric with the output name.
    """

    if output_count == 1:
        return "val_top1_accuracy"
    return "val_face_recognition_top1_accuracy"
NEAR_ZERO_INTEROCULAR_PIXELS = 1e-6
IMAGE_DIAGONAL_PIXELS = float(IMAGE_SIZE) * math.sqrt(2.0)
LEFT_EYE = 0
RIGHT_EYE = 1


def recognition_metrics():
    """Sparse top-1 and top-5 accuracy for integer class labels."""

    return [
        keras.metrics.SparseTopKCategoricalAccuracy(k=1, name="top1_accuracy"),
        keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_accuracy"),
    ]


def landmark_metrics():
    """Localization metrics attached to the landmarks output."""

    return [
        NormalizedCoordinateMSE(),
        PixelCoordinateMSE(),
        MeanEuclideanLandmarkError(),
        DiagonalNormalizedMeanError(),
        InterocularNormalizedMeanError(),
        NearZeroInterocularCount(),
    ]


def _per_sample_element_mean(values):
    batch = tf.shape(values)[0]
    flat = tf.reshape(values, (batch, -1))
    return tf.reduce_mean(flat, axis=1)


def _point_distances(y_true, y_pred):
    true_pixels = denormalize_landmarks(y_true)
    pred_pixels = denormalize_landmarks(y_pred)
    return true_pixels, pred_pixels, tf.norm(pred_pixels - true_pixels, axis=-1)


def _ground_truth_eye_distance(true_pixels):
    left_eye = true_pixels[:, LEFT_EYE, :]
    right_eye = true_pixels[:, RIGHT_EYE, :]
    return tf.norm(left_eye - right_eye, axis=-1)


def _accumulate(total, count, per_sample, sample_weight):
    per_sample = tf.cast(per_sample, tf.float32)
    if sample_weight is None:
        total.assign_add(tf.reduce_sum(per_sample))
        count.assign_add(tf.cast(tf.shape(per_sample)[0], tf.float32))
        return
    weights = tf.cast(tf.reshape(sample_weight, (tf.shape(per_sample)[0],)), tf.float32)
    total.assign_add(tf.reduce_sum(per_sample * weights))
    count.assign_add(tf.reduce_sum(weights))


class _MeanMetric(keras.metrics.Metric):
    def __init__(self, name, dtype=None):
        super().__init__(name=name, dtype=dtype)
        self.total = self.add_variable(shape=(), initializer="zeros", name="total")
        self.count = self.add_variable(shape=(), initializer="zeros", name="count")

    def result(self):
        return tf.math.divide_no_nan(self.total, self.count)


@keras.saving.register_keras_serializable(package="pifr")
class NormalizedCoordinateMSE(_MeanMetric):
    """Mean squared error in normalized landmark coordinates."""

    def __init__(self, name="normalized_mse", dtype=None):
        super().__init__(name=name, dtype=dtype)

    def update_state(self, y_true, y_pred, sample_weight=None):
        error = tf.square(tf.cast(y_pred, tf.float32) - tf.cast(y_true, tf.float32))
        _accumulate(self.total, self.count, _per_sample_element_mean(error), sample_weight)


@keras.saving.register_keras_serializable(package="pifr")
class PixelCoordinateMSE(_MeanMetric):
    """Mean squared error after converting both tensors to pixels."""

    def __init__(self, name="pixel_mse", dtype=None):
        super().__init__(name=name, dtype=dtype)

    def update_state(self, y_true, y_pred, sample_weight=None):
        true_pixels, pred_pixels, _ = _point_distances(y_true, y_pred)
        error = tf.square(pred_pixels - true_pixels)
        _accumulate(self.total, self.count, _per_sample_element_mean(error), sample_weight)


@keras.saving.register_keras_serializable(package="pifr")
class MeanEuclideanLandmarkError(_MeanMetric):
    """Mean Euclidean point error in pixels."""

    def __init__(self, name="mean_euclidean_pixels", dtype=None):
        super().__init__(name=name, dtype=dtype)

    def update_state(self, y_true, y_pred, sample_weight=None):
        _, _, distances = _point_distances(y_true, y_pred)
        per_sample = tf.reduce_mean(distances, axis=1)
        _accumulate(self.total, self.count, per_sample, sample_weight)


@keras.saving.register_keras_serializable(package="pifr")
class DiagonalNormalizedMeanError(_MeanMetric):
    """Mean Euclidean error divided by the fixed 250 by 250 image diagonal."""

    def __init__(self, name="diagonal_nme", dtype=None):
        super().__init__(name=name, dtype=dtype)
        self.diagonal = float(IMAGE_DIAGONAL_PIXELS)

    def update_state(self, y_true, y_pred, sample_weight=None):
        _, _, distances = _point_distances(y_true, y_pred)
        per_sample = tf.reduce_mean(distances, axis=1) / tf.constant(self.diagonal, tf.float32)
        _accumulate(self.total, self.count, per_sample, sample_weight)

    def get_config(self):
        config = super().get_config()
        config.update({"diagonal": self.diagonal})
        return config


@keras.saving.register_keras_serializable(package="pifr")
class InterocularNormalizedMeanError(_MeanMetric):
    """Mean Euclidean error divided by the ground-truth interocular distance.

    Samples with an eye distance at or below ``epsilon`` pixels are kept.
    A zero distance makes this result infinite.
    """

    def __init__(self, name="interocular_nme", epsilon=NEAR_ZERO_INTEROCULAR_PIXELS, dtype=None):
        super().__init__(name=name, dtype=dtype)
        self.epsilon = float(epsilon)

    def update_state(self, y_true, y_pred, sample_weight=None):
        true_pixels, _, distances = _point_distances(y_true, y_pred)
        per_sample = tf.reduce_mean(distances, axis=1)
        eye_distance = _ground_truth_eye_distance(true_pixels)
        _accumulate(self.total, self.count, tf.math.divide(per_sample, eye_distance), sample_weight)

    def get_config(self):
        config = super().get_config()
        config.update({"epsilon": self.epsilon})
        return config


@keras.saving.register_keras_serializable(package="pifr")
class NearZeroInterocularCount(keras.metrics.Metric):
    """Number of samples whose ground-truth eye distance is near zero.

    The threshold is 1e-6 pixels. This count does not remove those samples
    from the interocular mean.
    """

    def __init__(self, name="interocular_near_zero_count", epsilon=NEAR_ZERO_INTEROCULAR_PIXELS, dtype=None):
        super().__init__(name=name, dtype=dtype)
        self.epsilon = float(epsilon)
        self.affected = self.add_variable(shape=(), initializer="zeros", name="affected")

    def update_state(self, y_true, y_pred, sample_weight=None):
        del y_pred, sample_weight
        true_pixels = denormalize_landmarks(y_true)
        eye_distance = _ground_truth_eye_distance(true_pixels)
        near_zero = tf.cast(eye_distance <= self.epsilon, tf.float32)
        self.affected.assign_add(tf.reduce_sum(near_zero))

    def result(self):
        return self.affected

    def get_config(self):
        config = super().get_config()
        config.update({"epsilon": self.epsilon})
        return config
