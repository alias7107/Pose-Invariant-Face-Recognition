#!/usr/bin/env python3
"""Architecture tests for the revised multi-task face models."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
_KERAS_HOME = tempfile.mkdtemp(prefix="pifr-keras-home-")
os.environ["KERAS_HOME"] = _KERAS_HOME

import keras
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_config import (
    FUSION_FEATURE_DIM,
    IDENTITY_FEATURE_DIM,
    LANDMARK_FEATURE_DIM,
    LANDMARK_NORMALIZATION_DIVISOR,
    ModelConfig,
)
from models.attention import SpatialAttention
from models.backbones import ResNet50Preprocess, is_batch_normalization
from models.losses import (
    compile_model,
    denormalize_landmarks,
    landmark_pixel_error,
    make_recognition_loss,
    normalize_landmarks,
)
from models.model_factory import (
    build_model,
    forward_outputs,
    measure_task_gradients,
    nested_backbone,
)

NUM_CLASSES = 4
BATCH_SIZE = 2


def _build(variant: str, **overrides) -> tuple[keras.Model, ModelConfig]:
    keras.utils.set_random_seed(42)
    config = ModelConfig(variant=variant, num_classes=NUM_CLASSES, **overrides)
    return build_model(config), config


def _call_inputs(layer):
    node = layer._inbound_nodes[0]
    return list(node.arguments.keras_tensors)


class ModelArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recognition, cls.recognition_config = _build("recognition_only")
        cls.independent, cls.independent_config = _build("independent_mtl")
        cls.fusion, cls.fusion_config = _build("fusion_mtl")
        cls.fusion_unsupervised, cls.fusion_unsupervised_config = _build(
            "fusion_no_landmark_supervision"
        )
        cls.models = {
            "recognition_only": cls.recognition,
            "independent_mtl": cls.independent,
            "fusion_mtl": cls.fusion,
            "fusion_no_landmark_supervision": cls.fusion_unsupervised,
        }

    def test_input_shape_and_single_image_input(self) -> None:
        for model in self.models.values():
            self.assertEqual(tuple(model.input_shape), (None, 250, 250, 3))
            self.assertEqual(len(model.inputs), 1)
            self.assertEqual(model.input.dtype, tf.float32)
            self.assertEqual(model.input.name.split(":")[0], "image")

    def test_output_shapes_for_all_variants(self) -> None:
        images = tf.zeros((BATCH_SIZE, 250, 250, 3), dtype=tf.float32)
        recognition = forward_outputs(self.recognition, images, training=False)
        self.assertEqual(set(recognition.keys()), {"face_recognition"})
        self.assertEqual(tuple(recognition["face_recognition"].shape), (BATCH_SIZE, NUM_CLASSES))
        for name in ("independent_mtl", "fusion_mtl", "fusion_no_landmark_supervision"):
            outputs = forward_outputs(self.models[name], images, training=False)
            self.assertEqual(set(outputs.keys()), {"face_recognition", "landmarks"})
            self.assertEqual(tuple(outputs["face_recognition"].shape), (BATCH_SIZE, NUM_CLASSES))
            self.assertEqual(tuple(outputs["landmarks"].shape), (BATCH_SIZE, 5, 2))

    def test_feature_dimensions(self) -> None:
        for model in self.models.values():
            self.assertEqual(int(model.get_layer("identity_features").output.shape[-1]), IDENTITY_FEATURE_DIM)
        for name in ("independent_mtl", "fusion_mtl", "fusion_no_landmark_supervision"):
            model = self.models[name]
            self.assertEqual(
                int(model.get_layer("landmark_features").output.shape[-1]),
                LANDMARK_FEATURE_DIM,
            )
        for name in ("fusion_mtl", "fusion_no_landmark_supervision"):
            fusion = self.models[name].get_layer("landmark_guided_fusion")
            self.assertEqual(int(fusion.output.shape[-1]), FUSION_FEATURE_DIM)
            self.assertEqual(FUSION_FEATURE_DIM, 640)
        self.assertFalse(any(layer.name == "landmark_guided_fusion" for layer in self.independent.layers))

    def test_softmax_and_predictions_are_finite(self) -> None:
        images, _, _ = self._batch()
        for model in self.models.values():
            outputs = forward_outputs(model, images, training=False)
            probabilities = outputs["face_recognition"].numpy()
            self.assertTrue(np.isfinite(probabilities).all())
            sums = probabilities.sum(axis=-1)
            np.testing.assert_allclose(sums, np.ones(BATCH_SIZE), atol=1e-5)
            if "landmarks" in outputs:
                self.assertTrue(np.isfinite(outputs["landmarks"].numpy()).all())

    def test_losses_are_finite_and_logged_separately(self) -> None:
        images, labels, landmarks = self._batch()
        for model, config in (
            (self.fusion, self.fusion_config),
            (self.fusion_unsupervised, self.fusion_unsupervised_config),
        ):
            compile_model(model, config)
            logs = model.evaluate(
                images,
                {"face_recognition": labels, "landmarks": landmarks},
                batch_size=BATCH_SIZE,
                verbose=0,
                return_dict=True,
            )
            self.assertIn("face_recognition_loss", logs)
            self.assertIn("landmarks_loss", logs)
            self.assertTrue(math.isfinite(logs["loss"]))
            self.assertTrue(math.isfinite(logs["face_recognition_loss"]))
            self.assertTrue(math.isfinite(logs["landmarks_loss"]))
            weighted = (
                logs["face_recognition_loss"] * config.recognition_loss_weight
                + logs["landmarks_loss"] * config.landmark_loss_weight
            )
            dense = model.get_layer("recognition_dense")
            regularization = float(dense.kernel_regularizer(dense.kernel).numpy())
            self.assertGreater(regularization, 0.0)
            self.assertAlmostEqual(logs["loss"], weighted + regularization, places=4)

    def test_landmark_normalization_and_inverse_do_not_clip(self) -> None:
        pixels = np.array([[0.0, 0.0], [249.0, 124.5], [10.0, 20.0]], dtype=np.float32)
        normalized = normalize_landmarks(pixels).numpy()
        np.testing.assert_allclose(normalized[0], [0.0, 0.0])
        np.testing.assert_allclose(normalized[1], [1.0, 124.5 / LANDMARK_NORMALIZATION_DIVISOR])
        np.testing.assert_allclose(denormalize_landmarks(normalized).numpy(), pixels)
        prediction = np.array([[[-0.2, 1.4]]], dtype=np.float32)
        restored = denormalize_landmarks(prediction).numpy()
        self.assertLess(restored[0, 0, 0], 0.0)
        self.assertGreater(restored[0, 0, 1], 249.0)
        error = landmark_pixel_error(np.array([[[0.0, 249.0]]], dtype=np.float32), prediction).numpy()
        np.testing.assert_allclose(error, restored - np.array([[[0.0, 249.0]]], dtype=np.float32))

    def test_spatial_attention_output_shape_and_formula(self) -> None:
        layer = SpatialAttention(name="spatial_attention_probe")
        features = tf.constant(np.random.default_rng(7).normal(size=(2, 6, 5, 4)).astype(np.float32))
        output = layer(features)
        self.assertEqual(tuple(output.shape), (2, 6, 5, 4))
        average_pool = tf.reduce_mean(features, axis=-1, keepdims=True)
        maximum_pool = tf.reduce_max(features, axis=-1, keepdims=True)
        pooled = tf.concat([average_pool, maximum_pool], axis=-1)
        kernel, bias = layer.conv.weights
        attention = tf.nn.sigmoid(tf.nn.conv2d(pooled, kernel, strides=1, padding="SAME") + bias)
        np.testing.assert_allclose(output.numpy(), (features * attention).numpy(), atol=1e-6)

    def test_backbone_freezing_and_batch_norm_policy(self) -> None:
        backbone = nested_backbone(self.recognition, "resnet")
        self.assertTrue(all(layer.trainable for layer in backbone.layers[-10:]))
        frozen_prefix = [
            layer
            for layer in backbone.layers[:-10]
            if not isinstance(layer, keras.layers.InputLayer)
        ]
        self.assertTrue(frozen_prefix)
        self.assertTrue(all(not layer.trainable for layer in frozen_prefix))
        trainable_ids = {id(variable) for variable in backbone.trainable_variables}
        weighted_tail = [layer for layer in backbone.layers[-10:] if layer.weights]
        weighted_prefix = [layer for layer in backbone.layers[:-10] if layer.weights]
        self.assertTrue(weighted_tail)
        self.assertTrue(weighted_prefix)
        self.assertTrue(
            all(any(id(weight) in trainable_ids for weight in layer.weights) for layer in weighted_tail)
        )
        self.assertTrue(
            all(all(id(weight) not in trainable_ids for weight in layer.weights) for layer in weighted_prefix)
        )
        self.assertTrue(self.recognition.get_layer("recognition_dense").trainable)
        self.assertTrue(self.recognition.get_layer("recognition_batch_norm").trainable)
        frozen_norm, _ = _build("recognition_only", freeze_batch_norm=True)
        frozen_backbone = nested_backbone(frozen_norm, "resnet")
        last_norm = [layer for layer in frozen_backbone.layers[-10:] if is_batch_normalization(layer)]
        last_other = [
            layer
            for layer in frozen_backbone.layers[-10:]
            if not is_batch_normalization(layer)
        ]
        self.assertTrue(last_norm)
        self.assertTrue(last_other)
        self.assertTrue(all(not layer.trainable for layer in last_norm))
        self.assertTrue(all(layer.trainable for layer in last_other))
        self.assertTrue(
            all(not layer.trainable for layer in frozen_backbone.layers if is_batch_normalization(layer))
        )
        trainable, _ = _build("recognition_only", freeze_recognition_except_last_n=None)
        self.assertGreater(
            sum(int(tf.size(variable)) for variable in trainable.trainable_variables),
            sum(int(tf.size(variable)) for variable in self.recognition.trainable_variables),
        )

    def test_serialization_round_trip(self) -> None:
        images, _, _ = self._batch()
        before = forward_outputs(self.fusion, images, training=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fusion_mtl.keras"
            self.fusion.save(path)
            loaded = keras.models.load_model(
                path,
                custom_objects={
                    "SpatialAttention": SpatialAttention,
                    "ResNet50Preprocess": ResNet50Preprocess,
                },
                compile=False,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                after = forward_outputs(loaded, images, training=False)
            structure_warnings = [
                item
                for item in caught
                if "structure of `inputs`" in str(item.message)
            ]
            self.assertEqual(structure_warnings, [])
            for key in before:
                np.testing.assert_allclose(before[key].numpy(), after[key].numpy(), atol=1e-5)
            np.testing.assert_allclose(
                self.fusion.get_layer("landmark_features").get_weights()[0],
                loaded.get_layer("landmark_features").get_weights()[0],
            )

    def test_fusion_variants_have_identical_parameter_counts(self) -> None:
        self.assertEqual(self.fusion.count_params(), self.fusion_unsupervised.count_params())
        self.assertEqual(
            sum(int(tf.size(variable)) for variable in self.fusion.trainable_variables),
            sum(int(tf.size(variable)) for variable in self.fusion_unsupervised.trainable_variables),
        )
        self.assertEqual(
            sum(int(tf.size(variable)) for variable in self.fusion.non_trainable_variables),
            sum(int(tf.size(variable)) for variable in self.fusion_unsupervised.non_trainable_variables),
        )
        self.assertEqual(self.fusion_unsupervised_config.landmark_loss_weight, 0.0)
        self.assertEqual(self.fusion_config.landmark_loss_weight, 1.0)

    def test_independent_classification_gradient_stops_at_landmark_branch(self) -> None:
        report = self._gradients("independent_mtl", self.independent)
        classification = report["classification_loss"]["groups"]
        for name in (
            "landmark_feature_dense_layer",
            "spatial_attention_convolution",
            "efficientnetv2b0_trainable_parameters",
        ):
            self._assert_disconnected(classification[name], name)
        self._assert_connected(classification["resnet50_trainable_parameters"], "resnet50")

    def test_fusion_classification_gradient_reaches_landmark_branch(self) -> None:
        report = self._gradients("fusion_mtl", self.fusion)
        classification = report["classification_loss"]["groups"]
        for name in (
            "landmark_feature_dense_layer",
            "spatial_attention_convolution",
            "efficientnetv2b0_trainable_parameters",
        ):
            self._assert_connected(classification[name], name)

    def test_fusion_landmark_loss_reaches_landmark_branch(self) -> None:
        report = self._gradients("fusion_mtl", self.fusion)
        landmark = report["landmark_loss"]["groups"]
        for name in (
            "landmark_feature_dense_layer",
            "spatial_attention_convolution",
            "efficientnetv2b0_trainable_parameters",
        ):
            self._assert_connected(landmark[name], name)

    def test_unsupervised_fusion_classification_reaches_landmark_features(self) -> None:
        report = self._gradients("fusion_no_landmark_supervision", self.fusion_unsupervised)
        classification = report["classification_loss"]["groups"]
        for name in (
            "landmark_feature_dense_layer",
            "spatial_attention_convolution",
            "efficientnetv2b0_trainable_parameters",
        ):
            self._assert_connected(classification[name], name)

    def test_preprocessing_is_branch_specific(self) -> None:
        sample = np.array([[[[10.0, 20.0, 30.0]]]], dtype=np.float32)
        expected = keras.applications.resnet50.preprocess_input(sample.copy())
        produced = ResNet50Preprocess()(sample).numpy()
        np.testing.assert_allclose(produced, expected)
        self.assertFalse(np.allclose(produced, sample / 255.0))
        preprocess_layers = [layer for layer in self.fusion.layers if isinstance(layer, ResNet50Preprocess)]
        self.assertEqual(len(preprocess_layers), 1)
        resnet = nested_backbone(self.fusion, "resnet")
        efficientnet = nested_backbone(self.fusion, "efficientnet")
        preprocess_output = preprocess_layers[0].output
        self.assertTrue(any(tensor is preprocess_output for tensor in _call_inputs(resnet)))
        self.assertTrue(any(tensor is self.fusion.input for tensor in _call_inputs(efficientnet)))
        self.assertFalse(any(tensor is preprocess_output for tensor in _call_inputs(efficientnet)))
        rescaling = [
            layer for layer in efficientnet.layers if isinstance(layer, keras.layers.Rescaling)
        ]
        self.assertEqual(len(rescaling), 1)
        self.assertAlmostEqual(float(rescaling[0].scale), 1.0 / 255.0)
        self.assertFalse(any(isinstance(layer, keras.layers.Rescaling) for layer in resnet.layers))
        self.assertFalse(any(isinstance(layer, keras.layers.Normalization) for layer in self.fusion.layers))

    def test_weighted_sparse_crossentropy(self) -> None:
        labels = tf.constant([0, 1], dtype=tf.int32)
        probabilities = tf.constant([[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]], dtype=tf.float32)
        unweighted = make_recognition_loss()(labels, probabilities).numpy()
        weighted = make_recognition_loss((1.0, 3.0, 0.5))(labels, probabilities).numpy()
        per_sample = keras.losses.sparse_categorical_crossentropy(labels, probabilities).numpy()
        self.assertAlmostEqual(unweighted, float(per_sample.mean()), places=6)
        self.assertAlmostEqual(weighted, float((per_sample * np.array([1.0, 3.0])).mean()), places=6)
        self.assertNotAlmostEqual(weighted, unweighted, places=5)

    def test_flatten_pooling_remains_available(self) -> None:
        flattened, _ = _build("recognition_only", recognition_pooling="flatten")
        self.assertIsInstance(flattened.get_layer("recognition_pooling"), keras.layers.Flatten)
        self.assertIsInstance(self.recognition.get_layer("recognition_pooling"), keras.layers.GlobalAveragePooling2D)
        self.assertEqual(int(flattened.get_layer("identity_features").output.shape[-1]), IDENTITY_FEATURE_DIM)
        self.assertGreater(flattened.count_params(), self.recognition.count_params())

    def _assert_connected(self, group: dict, name: str) -> None:
        self.assertGreater(group["variable_count"], 0, name)
        self.assertTrue(group["finite"], f"{name} gradient was non-finite: {group}")
        self.assertFalse(group["all_none"], f"{name} gradient was missing: {group}")
        self.assertGreater(group["aggregate_l2_norm"], 0.0, f"{name} gradient norm was {group}")
        self.assertTrue(math.isfinite(group["aggregate_l2_norm"]), group)

    def _assert_disconnected(self, group: dict, name: str) -> None:
        self.assertGreater(group["variable_count"], 0, name)
        self.assertTrue(group["all_none"], f"{name} unexpectedly received a gradient: {group}")
        self.assertEqual(group["aggregate_l2_norm"], 0.0, group)

    def _gradients(self, variant: str, model: keras.Model) -> dict:
        cache = getattr(self.__class__, "_gradient_cache", None)
        if cache is None:
            cache = {}
            self.__class__._gradient_cache = cache
        if variant not in cache:
            cache[variant] = measure_task_gradients(model, NUM_CLASSES, BATCH_SIZE)
            self._print_norms(variant, cache[variant])
        return cache[variant]

    @staticmethod
    def _print_norms(variant: str, report: dict) -> None:
        compact = {
            kind: {
                name: group["aggregate_l2_norm"]
                for name, group in payload["groups"].items()
            }
            for kind, payload in report.items()
            if isinstance(payload, dict) and "groups" in payload
        }
        print(f"GRADIENT_NORMS {variant} {json.dumps(compact)}", file=sys.stderr)

    @staticmethod
    def _batch():
        generator = np.random.default_rng(11)
        images = generator.uniform(0.0, 255.0, size=(BATCH_SIZE, 250, 250, 3)).astype(np.float32)
        labels = np.array([0, 1], dtype=np.int32)
        landmarks = np.tile(
            np.array(
                [[0.2, 0.3], [0.4, 0.35], [0.5, 0.5], [0.35, 0.7], [0.65, 0.75]],
                dtype=np.float32,
            ),
            (BATCH_SIZE, 1, 1),
        )
        return images, labels, landmarks


def tearDownModule() -> None:
    downloaded = [
        path
        for path in Path(_KERAS_HOME).rglob("*")
        if path.is_file() and path.stat().st_size > 4096
    ]
    if downloaded:
        raise AssertionError(
            "pretrained weights were downloaded: " + ", ".join(str(path) for path in downloaded)
        )


if __name__ == "__main__":
    unittest.main()
