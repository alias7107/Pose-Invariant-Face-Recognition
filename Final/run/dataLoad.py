import os
import numpy as np
import cv2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout, Reshape, Attention, Concatenate
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import EfficientNetB0
import tensorflow as tf
from tensorflow.keras.layers import Conv2D
import json
import matplotlib.pyplot as plt
import tensorflow.keras.backend as K
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.regularizers import l2
from collections import defaultdict



# Spatial Attention Mechanism
def spatial_attention(input_tensor):
    kernel_size = 7
    avg_pool = tf.reduce_mean(input_tensor, axis=-1, keepdims=True)
    max_pool = tf.reduce_max(input_tensor, axis=-1, keepdims=True)
    concat = Concatenate(axis=-1)([avg_pool, max_pool])
    attention = Conv2D(1, kernel_size=kernel_size, strides=1, padding='same', activation='sigmoid')(concat)
    return input_tensor * attention


def load_dataset(base_path, image_size=(250, 250)):
    data = []
    bounding_boxes = []
    landmarks = []
    labels = []

    label_map = {}
    label_index = 0

    for folder_name in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder_name)
        if os.path.isdir(folder_path):
            for file_name in os.listdir(folder_path):
                if file_name.endswith(".jpg"):
                    image_path = os.path.join(folder_path, file_name)
                    image = cv2.imread(image_path)

                    # Initialize placeholders
                    current_landmarks = np.zeros((5, 2))  # Default for 5 points
                    current_bounding_box = np.zeros(4)   # Default for bounding box

                    # Read landmarks
                    basename = os.path.splitext(file_name)[0]
                    landmark_file = os.path.join(folder_path, basename + "_landmarks.txt")
                    if os.path.exists(landmark_file):
                        with open(landmark_file, "r") as f:
                            landmark_data = [list(map(float, line.strip().split())) for line in f]
                            landmarks.append(np.array(landmark_data))

                        # Compute bounding box from landmarks
                        x_min = min([point[0] for point in landmark_data])
                        y_min = min([point[1] for point in landmark_data])
                        x_max = max([point[0] for point in landmark_data])
                        y_max = max([point[1] for point in landmark_data])
                        bounding_boxes.append([x_min, y_min, x_max - x_min, y_max - y_min])

                    # Append the image
                    data.append(image)

                    if folder_name not in label_map:
                        label_map[folder_name] = label_index
                        label_index += 1
                    labels.append(label_map[folder_name])

    # Convert to NumPy arrays
    data = np.array(data)
    bounding_boxes = np.array(bounding_boxes)
    landmarks = np.array(landmarks)
    labels = to_categorical(labels, num_classes=len(label_map))

    return data, bounding_boxes, landmarks, labels, label_map

base_path = "/Users/ashkeyevli/Desktop/diplom/augmentedimages2"

data, boxes, landmarks, labels, label_map = load_dataset(base_path)
np.save("/Final/run/ignore/data/data.npy", data)
np.save("/Final/run/ignore/data/boxes.npy", boxes)
np.save("/Final/run/ignore/data/landmarks.npy", landmarks)
np.save("/Final/run/ignore/data/labels.npy", labels)
np.save("/Final/run/ignore/data/label_map.npy", label_map)