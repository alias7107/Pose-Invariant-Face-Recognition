import os

import cv2
import numpy as np
from tensorflow.keras.models import load_model


def getLabelMap(base_path):

    labels = []

    label_map = {}
    label_index = 0

    for folder_name in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder_name)
        if os.path.isdir(folder_path):
            for file_name in os.listdir(folder_path):
                if file_name.endswith(".jpg"):
                    # Map label
                    if folder_name not in label_map:
                        label_map[folder_name] = label_index
                        label_index += 1
                    labels.append(label_map[folder_name])


    return label_map

def draw_bbox(image_path, bbox, output_path):
    image = cv2.imread(image_path)
    x, y, w, h = bbox
    x_min, y_min, x_max, y_max = int(x), int(y), int(x + w), int(y + h)
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    cv2.imwrite(output_path, image)

def detect_recognize_landmarks(image_path, model, input_size=(224, 224)):
    image = cv2.imread(image_path)
    image_resized = cv2.resize(image, input_size)
    image_resized = np.expand_dims(image_resized, axis=0)

    # Predict bounding box, recognition, and landmarks
    bbox_pred, recog_pred, landmark_pred = model.predict(image_resized)
    bbox_pred = bbox_pred[0]
    label_pred = np.argmax(recog_pred, axis=1)[0]
    landmark_pred = landmark_pred[0].reshape(-1, 2)

    return bbox_pred, label_pred, landmark_pred

# Example inference
model = load_model("models/multi_task_model.h5")
image_path = "/Users/ashkeyevli/Desktop/diplom/images/Bill_Frist/Bill_Frist_1.jpg"
bbox, label, landmarks = detect_recognize_landmarks(image_path, model)
output_path = "output_with_bbox.jpg"
draw_bbox(image_path, bbox, output_path)
labelMap = getLabelMap("/Users/ashkeyevli/Desktop/diplom/images")
label_name = next(key for key, value in labelMap.items() if value == label)
print(f"Bounding Box: {bbox}, Label: {label_name}, Landmarks: {landmarks}")