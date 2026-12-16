"""CBAM-style spatial attention used by the landmark branch."""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import tensorflow as tf


@keras.saving.register_keras_serializable(package="pifr")
class SpatialAttention(keras.layers.Layer):
    """Spatial attention map from channel-wise average and maximum pooling.

    The map is a sigmoid-activated 7x7 convolution over the pooled channels.
    It multiplies the input feature map and does not change its shape.
    """

    def __init__(self, kernel_size: int = 7, **kwargs) -> None:
        super().__init__(**kwargs)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.kernel_size = int(kernel_size)
        self.conv = keras.layers.Conv2D(
            filters=1,
            kernel_size=self.kernel_size,
            strides=1,
            padding="same",
            activation="sigmoid",
            use_bias=True,
            name="spatial_attention_conv",
        )

    def build(self, input_shape):
        spatial_shape = tuple(input_shape[:-1])
        self.conv.build(spatial_shape + (2,))

    def call(self, inputs, training=None):
        average_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        maximum_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        pooled = tf.concat([average_pool, maximum_pool], axis=-1)
        attention_map = self.conv(pooled, training=training)
        return tf.multiply(inputs, attention_map)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update({"kernel_size": self.kernel_size})
        return config
