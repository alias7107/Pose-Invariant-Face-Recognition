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
from mtcnn import MTCNN
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import ReduceLROnPlateau


def align_face(image, image_size=(224, 224)):
    detector = MTCNN()
    detections = detector.detect_faces(image)

    if len(detections) > 0:
        detection = detections[0]  # Use the first detected face
        keypoints = detection['keypoints']

        # Extract facial landmarks
        left_eye = keypoints['left_eye']
        right_eye = keypoints['right_eye']
        nose = keypoints['nose']
        mouth_left = keypoints['mouth_left']
        mouth_right = keypoints['mouth_right']

        # Define desired coordinates for alignment
        desired_left_eye = (0.35, 0.35)
        desired_face_width, desired_face_height = image_size

        # Calculate desired positions
        desired_right_eye = (1.0 - desired_left_eye[0], desired_left_eye[1])

        # Compute the angle between the eyes
        delta_x = right_eye[0] - left_eye[0]
        delta_y = right_eye[1] - left_eye[1]
        angle = np.degrees(np.arctan2(delta_y, delta_x))

        # Calculate the center between the eyes
        eyes_center = ((left_eye[0] + right_eye[0]) // 2, (left_eye[1] + right_eye[1]) // 2)

        # Compute the scale of the new face
        dist = np.sqrt(delta_x ** 2 + delta_y ** 2)
        desired_dist = (desired_right_eye[0] - desired_left_eye[0]) * desired_face_width
        scale = desired_dist / dist

        # Get the transformation matrix for alignment
        M = cv2.getRotationMatrix2D(eyes_center, angle, scale)

        # Update the translation component of the matrix
        t_x = desired_face_width * 0.5
        t_y = desired_face_height * desired_left_eye[1]
        M[0, 2] += (t_x - eyes_center[0])
        M[1, 2] += (t_y - eyes_center[1])

        # Apply the affine transformation
        aligned_face = cv2.warpAffine(image, M, (desired_face_width, desired_face_height), flags=cv2.INTER_CUBIC)

        return aligned_face
    else:
        # If no face is detected, resize the original image
        return cv2.resize(image, image_size)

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
                    # aligned_image = align_face(image, image_size)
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

# Load dataset
base_path = "/Users/ashkeyevli/Desktop/diplom/images"
data, boxes, landmarks, labels, label_map = load_dataset(base_path)
data = data/255.0


# Shared Backbone
input_layer = Input(shape=(224, 224, 3))
backbone = ResNet50(include_top=False, weights="imagenet", input_tensor=input_layer)
x = Flatten()(backbone.output)


# Shared Intermediate Layers
shared_layer = Dense(512, activation="relu", name="shared_dense_1")(x)
shared_layer = Dropout(0.5, name="shared_dropout")(shared_layer)


# Detection Head: Bounding Box Regression
bbox_head = Dense(128, activation="relu")(shared_layer)
bbox_head = Dropout(0.5)(bbox_head)
bbox_output = Dense(4, activation="linear", name="bounding_box")(bbox_head)  # [x, y, w, h]

# Recognition Head: Face Classification
recog_head = Dense(256, activation="relu")(shared_layer)
recog_head = Dropout(0.5)(recog_head)
recog_output = Dense(3928, activation="softmax", name="face_recognition")(recog_head)

# Landmark Regression Head
landmark_head = Dense(128, activation="relu")(shared_layer)
landmark_head = Dropout(0.5)(landmark_head)
landmark_output = Dense(10, activation="linear")(landmark_head)  # 10 coordinates
landmark_output = Reshape((5, 2), name="landmarks")(landmark_output)  # Reshape to (5, 2)

# Combine Heads into a Multi-Task Model
model = Model(inputs=input_layer, outputs=[bbox_output, recog_output, landmark_output])
loss_weights = {"bounding_box": 1.0, "face_recognition": 1.0, "landmarks": 0.5}

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss={
        "bounding_box": "mean_squared_error",
        "face_recognition": "categorical_crossentropy",
        "landmarks": "mean_squared_error",
    },
    loss_weights=loss_weights,
    metrics={
        "bounding_box": "mse",
        "face_recognition": "accuracy",
        "landmarks": "mse",
    },
)
checkpoint_callback = tensorflow.keras.callbacks.ModelCheckpoint(
    filepath="models/multi_task_model_epoch_{epoch:02d}.h5",  # Include epoch number in file name
    save_best_only=False,  # Save all models, not just the best one
    save_weights_only=False,  # Save the full model, including architecture
    verbose=1
)
class_weights = compute_class_weight("balanced", classes=np.unique(labels.argmax(axis=1)), y=labels.argmax(axis=1))
class_weights_dict = dict(enumerate(class_weights))
# Reduce learning rate when validation loss plateaus
lr_scheduler = ReduceLROnPlateau(
    monitor="val_loss",     # Metric to monitor
    factor=0.5,             # Factor by which the learning rate will be reduced
    patience=5,             # Number of epochs with no improvement before reducing
    min_lr=1e-6,            # Minimum learning rate
    verbose=1
)
sample_weights = np.zeros((len(labels),))
for i, label in enumerate(labels.argmax(axis=1)):  # Get class indices
    sample_weights[i] = class_weights_dict[label]

# Combine sample weights for all tasks
sample_weight_dict = {
    "bounding_box": np.ones((len(labels),)),  # Equal weight for bounding box
    "face_recognition": sample_weights,      # Class-weighted samples
    "landmarks": np.ones((len(labels),)),    # Equal weight for landmarks
}
# Train the model
model.fit(
    data,
    {
        "bounding_box": boxes,
        "face_recognition": labels,
        "landmarks": landmarks,
    },
    validation_split=0.2,
    epochs=20,
    batch_size=32,
    sample_weight=sample_weight_dict,  # Use sample weights
    callbacks=[checkpoint_callback, lr_scheduler],  # Use the updated callback
)
model.save("models/multi_task_model.h5")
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