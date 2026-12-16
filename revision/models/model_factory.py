"""Factories for the four compared face-model variants."""

from __future__ import annotations

from typing import Dict, Iterable, List

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import tensorflow as tf

from model_config import ModelConfig
from models.backbones import build_identity_features, build_landmark_branch


def build_model(config: ModelConfig) -> keras.Model:
    """Build one variant.

    Ground-truth landmarks are not model inputs. Fusion does not stop the
    gradient between the classifier and the landmark feature extractor.
    """

    inputs = keras.Input(shape=config.input_shape, dtype="float32", name="image")
    identity_features, recognition_backbone = build_identity_features(inputs, config)
    outputs = {}
    landmark_backbone = None
    if config.uses_landmark_branch:
        landmark_features, landmarks, landmark_backbone = build_landmark_branch(inputs, config)
        outputs["landmarks"] = landmarks
        if config.uses_feature_fusion:
            classifier_features = keras.layers.Concatenate(
                axis=-1,
                name="landmark_guided_fusion",
            )([identity_features, landmark_features])
        else:
            classifier_features = identity_features
    else:
        classifier_features = identity_features
    outputs["face_recognition"] = keras.layers.Dense(
        config.num_classes,
        activation="softmax",
        dtype="float32",
        name="face_recognition",
    )(classifier_features)
    ordered_outputs = {}
    if "face_recognition" in outputs:
        ordered_outputs["face_recognition"] = outputs["face_recognition"]
    if "landmarks" in outputs:
        ordered_outputs["landmarks"] = outputs["landmarks"]
    del recognition_backbone, landmark_backbone
    return keras.Model(inputs=inputs, outputs=ordered_outputs, name=config.variant)


def nested_backbone(model: keras.Model, family: str) -> keras.Model:
    matches = [
        layer
        for layer in model.layers
        if isinstance(layer, keras.Model) and family in layer.name.lower()
    ]
    if len(matches) != 1:
        found = [layer.name for layer in matches]
        raise ValueError(f"expected one {family} backbone, found {found}")
    return matches[0]


def _variable_groups(model: keras.Model) -> Dict[str, List[tf.Variable]]:
    groups = {
        "resnet50_trainable_parameters": list(
            nested_backbone(model, "resnet").trainable_variables
        ),
        "identity_dense_layer": list(model.get_layer("recognition_dense").trainable_variables),
    }
    layer_names = {layer.name for layer in model.layers}
    if "landmark_features" in layer_names:
        groups["landmark_feature_dense_layer"] = list(
            model.get_layer("landmark_features").trainable_variables
        )
        groups["spatial_attention_convolution"] = list(
            model.get_layer("spatial_attention").trainable_variables
        )
        groups["efficientnetv2b0_trainable_parameters"] = list(
            nested_backbone(model, "efficientnet").trainable_variables
        )
    return groups


def _aggregate_l2(gradients: Iterable[tf.Tensor]) -> float:
    squares = [
        tf.reduce_sum(tf.square(tf.cast(gradient, tf.float32)))
        for gradient in gradients
        if gradient is not None
    ]
    if not squares:
        return 0.0
    return float(tf.sqrt(tf.add_n(squares)).numpy())


def _synthetic_batch(num_classes: int, batch_size: int, seed: int):
    generator = np.random.default_rng(seed)
    images = np.zeros((batch_size, 250, 250, 3), dtype=np.float32)
    columns, rows = np.meshgrid(np.arange(250), np.arange(250))
    for index in range(batch_size):
        images[index, :, :, 0] = (columns * (3 * (index + 1))) % 256
        images[index, :, :, 1] = (rows * (5 * (index + 2))) % 256
        images[index, :, :, 2] = ((columns + rows + 20 * (index + 1)) * 7) % 256
        images[index, 40:140, 50:160, :] = 40.0 + 50.0 * index
    images += generator.uniform(0.0, 1.0, size=images.shape).astype(np.float32)
    labels = np.arange(batch_size, dtype=np.int32) % num_classes
    base = np.array(
        [[0.20, 0.30], [0.40, 0.35], [0.50, 0.55], [0.35, 0.70], [0.65, 0.75]],
        dtype=np.float32,
    )
    landmarks = np.stack([base[::-1] if index % 2 else base for index in range(batch_size)])
    return (
        tf.constant(images),
        tf.constant(labels),
        tf.constant(landmarks),
    )


def pack_model_inputs(model: keras.Model, images):
    """Match the container Keras stored for this model's inputs.

    A model built in memory keeps a single ``image`` tensor. Keras 3.10 writes
    that input as a one-element list and reloads it in that form. A bare NumPy
    array does not take the automatic one-element wrap, which warns that the
    input structure does not match ``['image']``.
    """

    struct = getattr(model, "_inputs_struct", None)
    if isinstance(struct, list):
        return [images]
    if isinstance(struct, tuple):
        return (images,)
    return images


def forward_outputs(model: keras.Model, images, training: bool = False) -> dict:
    """Return a name-to-tensor mapping for one forward pass."""

    outputs = model(pack_model_inputs(model, images), training=training)
    if isinstance(outputs, dict):
        return outputs
    names = list(model.output_names)
    if len(names) == 1:
        return {names[0]: outputs}
    return {name: output for name, output in zip(names, outputs)}


def measure_task_gradients(
    model: keras.Model,
    num_classes: int,
    batch_size: int = 2,
    seed: int = 42,
) -> dict:
    """Gradient norms of isolated data losses.

    The forward pass uses inference mode so dropout cannot randomly mask a
    connection. Regularization losses are not added. A missing connection is
    reported as ``all_none`` with an aggregate norm of 0.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    images, labels, landmark_targets = _synthetic_batch(num_classes, batch_size, seed)
    groups = _variable_groups(model)

    def isolate(kind: str) -> dict:
        with tf.GradientTape(persistent=True) as tape:
            outputs = forward_outputs(model, images, training=False)
            if kind == "classification":
                loss = tf.reduce_mean(
                    keras.losses.sparse_categorical_crossentropy(
                        labels,
                        outputs["face_recognition"],
                    )
                )
            else:
                loss = tf.reduce_mean(tf.square(outputs["landmarks"] - landmark_targets))
        report = {"loss": float(loss.numpy()), "groups": {}}
        try:
            for name, variables in groups.items():
                gradients = tape.gradient(loss, variables)
                finite = all(
                    gradient is None or bool(tf.reduce_all(tf.math.is_finite(gradient)))
                    for gradient in gradients
                )
                report["groups"][name] = {
                    "variable_count": len(variables),
                    "aggregate_l2_norm": _aggregate_l2(gradients),
                    "all_none": all(gradient is None for gradient in gradients),
                    "finite": finite,
                }
        finally:
            del tape
        return report

    measurement = {
        "forward_pass": "inference",
        "batch_size": batch_size,
        "num_classes": num_classes,
        "includes_regularization": False,
        "classification_loss": isolate("classification"),
    }
    if "landmarks" in model.output_names:
        measurement["landmark_loss"] = isolate("landmark")
    return measurement
