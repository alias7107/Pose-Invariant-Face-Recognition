import os
import pickle

import cv2
import tensorflow as tf
from keras import models
import numpy as np
from keras.src.layers import Dense
from sklearn.preprocessing import LabelEncoder
import keras


def load_data(base_path):
    data = []
    landmark_labels = []
    full_name_labels = []

    for folder_name in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder_name)
        if os.path.isdir(folder_path):
            for file in os.listdir(folder_path):
                # Construct the annotation file name
                basename = os.path.splitext(file)[0]
                annotation_file = os.path.join(folder_path, basename + '_landmarks.txt')
                if file.endswith(".jpg") and os.path.exists(annotation_file):
                    # Read the image
                    image_path = os.path.join(folder_path, file)
                    print(f"Processing image: {image_path}")
                    image = cv2.imread(image_path)
                    image = cv2.resize(image, (224, 224))
                    data.append(image)

                    # Read the annotation
                    with open(annotation_file, 'r') as annotation:
                        try:
                            landmarks = np.array([list(map(float, line.strip().split())) for line in annotation])
                        except:
                            print(f"Error reading annotation for: {os.path.join(folder_path, file)}")
                            continue

                    full_name_labels.append(folder_name)
                    landmark_labels.append(landmarks)

    # Encode face_recognition_labels
    le = LabelEncoder()
    full_name_labels = le.fit_transform(full_name_labels)
    full_name_labels = keras.utils.to_categorical(full_name_labels)
    # Save the label encoder
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    return np.array(data), np.array(landmark_labels), full_name_labels



# Test the model with new data
test_data, test_landmarks_labels, test_face_recognition_labels = load_data("/Users/ashkeyevli/Desktop/diplom/images")

# Assuming that you also have test labels for face recognition
# test_face_recognition_labels = ...
# Load the trained model
model = models.load_model("/Users/ashkeyevli/Desktop/diplom/FaceRecProjectt/modelTrain.h5")
model.summary()
# Evaluate the model
results = model.evaluate(test_data, {'landmarks': test_landmarks_labels, 'face_recognition': test_face_recognition_labels}, batch_size=32)
# Convert test data and labels to tf.data.Dataset
# dataset = tf.data.Dataset.from_tensor_slices((
#     test_data,
#     {'landmarks': test_landmarks_labels, 'face_recognition': test_face_recognition_labels}
# ))
# dataset = dataset.batch(32)  # Batch size
# results = model.evaluate(dataset)
print(results)
