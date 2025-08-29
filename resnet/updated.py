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




class VisualizationCallback(tf.keras.callbacks.Callback):
    def __init__(self, model, data, boxes, landmarks, labels, label_map, sample_index=0):
        self.model = model
        self.data = data
        self.boxes = boxes
        self.landmarks = landmarks
        self.labels = labels
        self.label_map = {v: k for k, v in label_map.items()}  # Reverse label map
        self.sample_index = sample_index

    def on_epoch_end(self, epoch, logs=None):
        sample_image = self.data[self.sample_index]
        sample_true_bbox = self.boxes[self.sample_index]
        sample_true_landmarks = self.landmarks[self.sample_index]
        sample_true_label_index = np.argmax(self.labels[self.sample_index])  # Get true class index
        sample_true_label_name = self.label_map.get(sample_true_label_index, "Unknown")  # Get true label name
        pred_label, pred_landmarks = self.model.predict(np.expand_dims(sample_image, axis=0))

        # Predict bounding box, landmarks, and label
        # pred_bbox, pred_label, pred_landmarks = self.model.predict(np.expand_dims(sample_image, axis=0))

        # pred_bbox = pred_bbox[0]  # Remove batch dimension
        pred_landmarks = pred_landmarks[0].reshape(-1, 2)  # Reshape to (5, 2)
        pred_label_index = np.argmax(pred_label[0])  # Get the class index
        pred_label_name = self.label_map.get(pred_label_index, "Unknown")
        print(sample_true_label_name)
        print(pred_label_name)

        # Visualize the sample with predictions
        fig, ax = plt.subplots(1, figsize=(6, 6))
        ax.imshow(sample_image)

        # Draw predicted bounding box
        # x, y, w, h = pred_bbox
        # rect = plt.Rectangle(
        #     (x, y), w, h, linewidth=2, edgecolor="blue", facecolor="none", label=f"Predicted: {pred_label_name}"
        # )
        # ax.add_patch(rect)

        # Draw ground truth bounding box
        # x, y, w, h = sample_true_bbox
        # rect_true = plt.Rectangle(
        #     (x, y), w, h, linewidth=2, edgecolor="green", facecolor="none", label=f"True: {sample_true_label_name}"
        # )
        # ax.add_patch(rect_true)

        # Plot predicted landmarks
        for lx, ly in pred_landmarks:
            ax.plot(lx, ly, "ro", label="Predicted Landmarks")

        # Plot true landmarks
        for lx, ly in sample_true_landmarks:
            ax.plot(lx, ly, "go", label="True Landmarks")

        ax.legend()
        ax.axis("off")
        plt.title(f"Epoch {epoch + 1}")
        plt.show()
        print("Training distribution:", np.sum(labels_train, axis=0))
        print("Validation distribution:", np.sum(labels_val, axis=0))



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

base_path = "/content/dataset/images"

data, boxes, landmarks, labels, label_map = load_dataset(base_path)

# Normalize pixel values
# Normalize pixel values
data = data / 255.0

# Define a single shared input layer
# Define a single shared input layer
input_layer = Input(shape=(250, 250, 3), name="input_layer")

# Task 1: Bounding Box Detection Backbone
bbox_backbone = EfficientNetB0(include_top=False, weights=None, input_tensor=input_layer)
for layer in bbox_backbone.layers:
    layer._name = f"bbox_{layer.name}"  # Prefix layers with "bbox_"
x_bbox = Flatten(name="bbox_flatten")(bbox_backbone.output)
x_bbox = Dropout(0.5, name="bbox_dropout")(x_bbox)
bbox_head = Dense(128, activation="relu", name="bbox_dense")(x_bbox)
bbox_output = Dense(4, activation="linear", name="bounding_box")(bbox_head)

# Task 2: Face Recognition Backbone
recog_backbone = MobileNetV3Small(include_top=False, weights="imagenet", input_tensor=input_layer)
# Use Global Average Pooling to handle arbitrary input sizes
# x_recog = tf.keras.layers.GlobalAveragePooling2D()(recog_backbone.output)

for layer in recog_backbone.layers:
    layer._name = f"recog_{layer.name}"  # Prefix layers with "recog_"
for layer in recog_backbone.layers[:-10]:  # Freeze all but the last 10 layers
    layer.trainable = False
num_classes = labels.shape[1]  # Get the number of unique classes

# Task 2: Face Recognition Backbone
x_recog = Flatten(name="recog_flatten")(recog_backbone.output)
x_recog = Dropout(0.5, name="recog_dropout")(x_recog)  # Increase dropout rate
x_recog = Dense(512, activation="relu", kernel_regularizer=l2(1e-4))(x_recog)  # Add L2 regularization
x_recog = BatchNormalization()(x_recog)  # Add Batch Normalization
x_recog = Dropout(0.5)(x_recog)  # Increase dropout rate
recog_output = Dense(num_classes, activation="softmax", name="face_recognition")(x_recog)

# Task 3: Landmark Detection Backbone
shared_backbone = EfficientNetB0(include_top=False, weights=None, input_tensor=input_layer)
for layer in shared_backbone.layers:
    layer._name = f"shared_{layer.name}"  # Prefix layers with "shared_"

shared_features = shared_backbone.output
# Apply spatial attention (ensure spatial_attention function is defined)
shared_features = spatial_attention(shared_features)
x_landmark = Flatten(name="landmark_flatten")(shared_features)
x_landmark = Dropout(0.5, name="landmark_dropout")(x_landmark)  # Increase dropout rate
landmark_head = Dense(128, activation="relu", name="landmark_dense")(x_landmark)
landmark_output = Dense(10, activation="linear", name="landmark_output")(landmark_head)
landmark_output = Reshape((5, 2), name="landmarks")(landmark_output)


# Combine all outputs into a single model
model = Model(
    inputs=input_layer,
    outputs=[recog_output, landmark_output],
    name="multi_task_model"
)


class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(np.argmax(labels, axis=1)),
    y=np.argmax(labels, axis=1)
)
class_weights = dict(enumerate(class_weights))

def weighted_categorical_crossentropy(class_weights):
    def loss_fn(y_true, y_pred):
        # Get the class weights for each sample
        weights = tf.reduce_sum(class_weights * y_true, axis=-1)
        # Compute the standard categorical crossentropy
        unweighted_loss = K.categorical_crossentropy(y_true, y_pred)
        # Scale the loss by the weights
        weighted_loss = weights * unweighted_loss
        return tf.reduce_mean(weighted_loss)
    return loss_fn


class_weight_tensor = tf.constant(list(class_weights.values()), dtype=tf.float32)
def focal_loss(alpha=0.25, gamma=2.0):
    def loss_fn(y_true, y_pred):
        y_pred = K.clip(y_pred, 1e-8, 1 - 1e-8)
        loss = -y_true * alpha * K.pow(1 - y_pred, gamma) * K.log(y_pred)
        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))
    return loss_fn

# Compile the model (add your optimizer, loss functions, and metrics as needed)
model.compile(
    optimizer="adam",
    loss={
        "face_recognition": weighted_categorical_crossentropy(class_weight_tensor),
        "landmarks": "mean_squared_error",
    },
        # loss_weights={"face_recognition": 5.0, "landmarks": 2.0},
    metrics={
        "face_recognition": "accuracy",
        "landmarks": "mse",
    },
)
print("Data shape:", data.shape)
print("Bounding Boxes shape:", boxes.shape)
print("Landmarks shape:", landmarks.shape)
print("Labels shape:", labels.shape)

# Attach the callback to your training process
visualization_callback = VisualizationCallback(
    model=model,
    data=data,
    boxes=boxes,
    landmarks=landmarks,
    labels=labels,
    label_map=label_map,
    sample_index=0,  # Choose a sample index for visualization
)
initial_learning_rate = 1e-4

lr_schedule = CosineDecayRestarts(
    initial_learning_rate,
    first_decay_steps=10,
    t_mul=2.0,
    m_mul=0.9,
    alpha=1e-6
)

def custom_data_generator(data, boxes, labels, landmarks, batch_size):
    while True:
        for i in range(0, len(data), batch_size):
            x_batch = data[i:i + batch_size]
            y_boxes = boxes[i:i + batch_size]
            y_labels = labels[i:i + batch_size]
            y_landmarks = landmarks[i:i + batch_size]

            yield x_batch, {
                # "bounding_box": y_boxes,
                "face_recognition": y_labels,
                "landmarks": y_landmarks
            }



batch_size = 16
steps_per_epoch = len(data) // batch_size

# Split the dataset
data_train, data_val, boxes_train, boxes_val, labels_train, labels_val, landmarks_train, landmarks_val = train_test_split(
    data, boxes, labels, landmarks, test_size=0.2, random_state=42
)

# Define separate generators for training and validation
train_generator = custom_data_generator(data_train, boxes_train, labels_train, landmarks_train, batch_size)
val_generator = custom_data_generator(data_val, boxes_val, labels_val, landmarks_val, batch_size)

# Update steps per epoch
steps_per_epoch = len(data_train) // batch_size
validation_steps = len(data_val) // batch_size
tensorboard_callback = TensorBoard(log_dir="logs", histogram_freq=1, write_graph=True)


# Train the model
model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_generator,
    validation_steps=validation_steps,
    epochs=40,
    callbacks=[visualization_callback, tensorboard_callback]
)
# Save the model
model.save("multi_task_model", save_format="tf")