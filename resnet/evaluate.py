import os
import numpy as np
import cv2
from sklearn.preprocessing import LabelEncoder
from sympy.printing.tensorflow import tensorflow
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout, Reshape
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model


def load_dataset(base_path, image_size=(224, 224)):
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
                    # Read the image
                    image_path = os.path.join(folder_path, file_name)
                    image = cv2.imread(image_path)
                    image = cv2.resize(image, image_size)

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

                    # Map label
                    if folder_name not in label_map:
                        label_map[folder_name] = label_index
                        label_index += 1
                    labels.append(label_map[folder_name])

    # One-hot encode labels for recognition
    labels = to_categorical(labels, num_classes=len(label_map))

    return np.array(data), np.array(bounding_boxes), np.array(landmarks), labels, label_map

model = load_model("models/multi_task_model.h5")

base_path = "/Users/ashkeyevli/Desktop/diplom/images"
data, boxes, landmarks, labels, label_map = load_dataset(base_path)


results = model.evaluate(
    data,
    {
        "bounding_box": boxes,
        "face_recognition": labels,
        "landmarks": landmarks,
    },
    batch_size=32,
)
print("Detection Loss:", results[1])
print("Recognition Accuracy:", results[3])
print("Landmark Regression Loss:", results[5])