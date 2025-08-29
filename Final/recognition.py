import os
import numpy as np
import cv2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout, Reshape, Attention, Concatenate
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import EfficientNetB0
import tensorflow as tf
from tensorflow.keras.layers import Conv2D
import tensorflow.keras.backend as K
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

base_path = "/content/dataset/imagesAugmented"

data, boxes, landmarks, labels, label_map = load_dataset(base_path)
np.save("/content/data.npy", data)
np.save("/content/boxes.npy", boxes)
np.save("/content/landmarks.npy", landmarks)
np.save("/content/labels.npy", labels)
np.save("/content/label_map.npy", label_map)

# Spatial Attention Mechanism
def spatial_attention(input_tensor):
    kernel_size = 7
    avg_pool = tf.reduce_mean(input_tensor, axis=-1, keepdims=True)
    max_pool = tf.reduce_max(input_tensor, axis=-1, keepdims=True)
    concat = Concatenate(axis=-1)([avg_pool, max_pool])
    attention = Conv2D(1, kernel_size=kernel_size, strides=1, padding='same', activation='sigmoid')(concat)
    return input_tensor * attention


data = np.load("/content/data.npy")
# boxes = np.load("/content/boxes.npy")
landmarks = np.load("/content/landmarks.npy")
labels = np.load("/content/labels.npy")
# label_map = np.load("/content/label_map.npy")


# Define a single shared input layer
input_layer = Input(shape=(250, 250, 3), name="input_layer")


# Task 2: Face Recognition Backbone
recog_backbone = MobileNetV3Small(include_top=False, weights="imagenet", input_tensor=input_layer)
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
initial_learning_rate = 1e-4

lr_schedule = CosineDecayRestarts(
    initial_learning_rate,
    first_decay_steps=10,
    t_mul=2.0,
    m_mul=0.9,
    alpha=1e-6
)
model.compile(
    optimizer=Adam(learning_rate=lr_schedule),
    loss={
        "face_recognition": weighted_categorical_crossentropy(class_weight_tensor),
        "landmarks": "mean_squared_error",
    },
        loss_weights={"face_recognition": 5.0, "landmarks": 2.0},
    metrics={
        "face_recognition": "accuracy",
        "landmarks": "mse",
    },
)
print("Data shape:", data.shape)
# print("Bounding Boxes shape:", boxes.shape)
print("Landmarks shape:", landmarks.shape)
print("Labels shape:", labels.shape)

# Attach the callback to your training process
# visualization_callback = VisualizationCallback(
#     model=model,
#     data=data,
#     boxes=boxes,
#     landmarks=landmarks,
#     labels=labels,
#     label_map=label_map,
#     sample_index=0,  # Choose a sample index for visualization
# )



def custom_data_generator(data, labels, landmarks, batch_size):
    while True:
        for i in range(0, len(data), batch_size):
            x_batch = data[i:i + batch_size]
            # y_boxes = boxes[i:i + batch_size]
            y_labels = labels[i:i + batch_size]
            y_landmarks = landmarks[i:i + batch_size]

            yield x_batch, {
                # "bounding_box": y_boxes,
                "face_recognition": y_labels,
                "landmarks": y_landmarks
            }



batch_size = 16
steps_per_epoch = len(data) // batch_size

train_indices = []
val_indices = []

# Group indices of data by class
class_indices = np.argmax(labels, axis=1)  # Convert one-hot labels to class indices
class_to_indices = defaultdict(list)

for idx, cls in enumerate(class_indices):
    class_to_indices[cls].append(idx)

# Initialize containers for train and validation indices
train_indices = []
val_indices = []

# Ensure 20% for validation while handling edge cases
for cls, indices in class_to_indices.items():
    np.random.shuffle(indices)  # Shuffle to randomize selection

    n_val = max(1, int(len(indices) * 0.2))  # Ensure at least 1 photo if class has >1 photo

    # Edge case handling
    if len(indices) == 1:  # If only one photo, it goes to training
        train_indices.extend(indices)
    else:
        val_indices.extend(indices[:n_val])     # First 20% for validation
        train_indices.extend(indices[n_val:])   # Remaining for training

# Convert lists to arrays
train_indices = np.array(train_indices)
val_indices = np.array(val_indices)

# Finalize splits
data_train, data_val = data[train_indices], data[val_indices]
# boxes_train, boxes_val = boxes[train_indices], boxes[val_indices]
labels_train, labels_val = labels[train_indices], labels[val_indices]
landmarks_train, landmarks_val = landmarks[train_indices], landmarks[val_indices]

# Define separate generators for training and validation
train_generator = custom_data_generator(data_train, labels_train, landmarks_train, batch_size)
val_generator = custom_data_generator(data_val, labels_val, landmarks_val, batch_size)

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
    callbacks=[tensorboard_callback]
)
preds = model.predict(data_val)
true_labels = np.argmax(labels_val, axis=1)
pred_labels = np.argmax(preds[0], axis=1)

from sklearn.metrics import classification_report
print(classification_report(true_labels, pred_labels))
# Save the model
model.save("multi_task_model", save_format="tf")
model.save('/content/drive/My Drive/models/multi_task_model')  # Adjust the path as needed
