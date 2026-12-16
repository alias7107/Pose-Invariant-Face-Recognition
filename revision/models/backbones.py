"""Recognition and landmark backbones with independent preprocessing."""

from __future__ import annotations

import inspect
import os
from typing import Optional

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras

from model_config import (
    IDENTITY_FEATURE_DIM,
    IDENTITY_L2,
    LANDMARK_DROPOUT,
    LANDMARK_FEATURE_DIM,
    LANDMARK_POINTS,
    ModelConfig,
    RECOGNITION_DROPOUT,
)
from models.attention import SpatialAttention


@keras.saving.register_keras_serializable(package="pifr")
class ResNet50Preprocess(keras.layers.Layer):
    """Official ResNet50 preprocessing for RGB images in [0, 255]."""

    def call(self, inputs, training=None):
        del training
        return keras.applications.resnet50.preprocess_input(inputs)


def is_batch_normalization(layer: keras.layers.Layer) -> bool:
    return isinstance(layer, keras.layers.BatchNormalization)


def apply_trainable_policy(
    backbone: keras.Model,
    freeze_except_last_n: Optional[int],
    freeze_batch_norm: bool,
) -> None:
    """Freeze a backbone prefix, then optionally freeze every batch-norm layer.

    ``freeze_except_last_n=10`` reproduces the original recognition setup.
    ``None`` leaves every non-input layer trainable. Batch-norm freezing is
    separate so fine-tuning can keep normalization statistics fixed.
    """

    def set_trainable(layer: keras.layers.Layer, trainable: bool) -> None:
        if isinstance(layer, keras.layers.InputLayer):
            return
        layer.trainable = trainable

    depth = len(backbone.layers)
    if freeze_except_last_n is not None and freeze_except_last_n > depth:
        raise ValueError(
            f"freeze_except_last_n={freeze_except_last_n} exceeds backbone depth {depth}"
        )
    # Keep the parent trainable so unfrozen children remain in trainable_variables.
    backbone.trainable = True
    if freeze_except_last_n is not None:
        cutoff = depth - freeze_except_last_n
        for layer in backbone.layers[:cutoff]:
            set_trainable(layer, False)
    if freeze_batch_norm:
        for layer in backbone.layers:
            if is_batch_normalization(layer):
                layer.trainable = False


def _application(constructor, name: str, **kwargs) -> keras.Model:
    signature = inspect.signature(constructor)
    if constructor is keras.applications.EfficientNetV2B0:
        if "include_preprocessing" not in signature.parameters:
            raise RuntimeError(
                "EfficientNetV2B0 has no include_preprocessing argument in this Keras build"
            )
        # The EfficientNet `name` argument selects the variant block config.
    elif "name" in signature.parameters:
        kwargs["name"] = name
    model = constructor(**kwargs)
    if model.name != name:
        model._name = name
    return model


def build_identity_features(inputs, config: ModelConfig):
    """ResNet50 recognition tower ending in a 512-dimensional feature vector."""

    preprocessed = ResNet50Preprocess(name="resnet50_preprocess")(inputs)
    backbone = _application(
        keras.applications.ResNet50,
        "resnet50_backbone",
        include_top=False,
        weights=config.recognition_weights,
        input_shape=config.input_shape,
    )
    apply_trainable_policy(
        backbone,
        config.freeze_recognition_except_last_n,
        config.freeze_batch_norm,
    )
    feature_map = backbone(preprocessed)
    if config.recognition_pooling == "gap":
        pooled = keras.layers.GlobalAveragePooling2D(name="recognition_pooling")(feature_map)
    else:
        pooled = keras.layers.Flatten(name="recognition_pooling")(feature_map)
    pooled = keras.layers.Dropout(RECOGNITION_DROPOUT, name="recognition_dropout_1")(pooled)
    hidden = keras.layers.Dense(
        IDENTITY_FEATURE_DIM,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(IDENTITY_L2),
        name="recognition_dense",
    )(pooled)
    hidden = keras.layers.BatchNormalization(name="recognition_batch_norm")(hidden)
    hidden = keras.layers.Dropout(RECOGNITION_DROPOUT, name="recognition_dropout_2")(hidden)
    identity_features = keras.layers.Identity(name="identity_features")(hidden)
    return identity_features, backbone


def build_landmark_branch(inputs, config: ModelConfig):
    """EfficientNetV2B0 tower with spatial attention and five-point regression.

    The image tensor is the raw RGB input. EfficientNetV2 applies its own
    preprocessing because ``include_preprocessing=True``.
    """

    backbone = _application(
        keras.applications.EfficientNetV2B0,
        "efficientnetv2b0_backbone",
        include_top=False,
        weights=config.landmark_weights,
        input_shape=config.input_shape,
        include_preprocessing=True,
    )
    apply_trainable_policy(
        backbone,
        config.freeze_landmark_except_last_n,
        config.freeze_batch_norm,
    )
    feature_map = backbone(inputs)
    attended = SpatialAttention(name="spatial_attention")(feature_map)
    flattened = keras.layers.Flatten(name="landmark_flatten")(attended)
    dropped = keras.layers.Dropout(LANDMARK_DROPOUT, name="landmark_dropout")(flattened)
    landmark_features = keras.layers.Dense(
        LANDMARK_FEATURE_DIM,
        activation="relu",
        name="landmark_features",
    )(dropped)
    coordinates = keras.layers.Dense(
        LANDMARK_POINTS * 2,
        activation="linear",
        dtype="float32",
        name="landmark_coordinates",
    )(landmark_features)
    landmarks = keras.layers.Reshape((LANDMARK_POINTS, 2), name="landmarks")(coordinates)
    return landmark_features, landmarks, backbone
