import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout, Reshape, Attention, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import EfficientNetV2B0, EfficientNetV2S, EfficientNetV2M,ResNet50
import tensorflow as tf
from tensorflow.keras.layers import Conv2D
import matplotlib.pyplot as plt
import tensorflow.keras.backend as K
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.regularizers import l2
from collections import defaultdict

class VisualizationCallback(tf.keras.callbacks.Callback):
    def __init__(self, model, data, landmarks, labels, label_map, sample_index=0):
        self.model = model
        self.data = data
        self.landmarks = landmarks
        self.labels = labels
        self.label_map = {v: k for k, v in label_map.items()}  # Reverse label map
        self.sample_index = sample_index

    def on_epoch_end(self, epoch, logs=None):
        sample_image = self.data[self.sample_index]
        sample_true_landmarks = self.landmarks[self.sample_index]
        sample_true_label_index = np.argmax(self.labels[self.sample_index])  # Get true class index
        sample_true_label_name = self.label_map.get(sample_true_label_index, "Unknown")  # Get true label name
        pred_label, pred_landmarks = self.model.predict(np.expand_dims(sample_image, axis=0))

        pred_landmarks = pred_landmarks[0].reshape(-1, 2)  # Reshape to (5, 2)
        pred_label_index = np.argmax(pred_label[0])  # Get the class index
        pred_label_name = self.label_map.get(pred_label_index, "Unknown")
        print("True label: " + sample_true_label_name)
        print("Predicted label: " + pred_label_name)

        # Visualize the sample with predictions
        fig, ax = plt.subplots(1, figsize=(6, 6))
        ax.imshow(sample_image)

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


# Spatial Attention Mechanism
def spatial_attention(input_tensor):
    kernel_size = 7
    avg_pool = tf.reduce_mean(input_tensor, axis=-1, keepdims=True)
    max_pool = tf.reduce_max(input_tensor, axis=-1, keepdims=True)
    concat = Concatenate(axis=-1)([avg_pool, max_pool])
    attention = Conv2D(1, kernel_size=kernel_size, strides=1, padding='same', activation='sigmoid')(concat)
    return input_tensor * attention


data = np.load("/Final/run/ignore/data/data.npy")
landmarks = np.load("/Final/run/ignore/data/landmarks.npy")
labels = np.load("/Final/run/ignore/data/labels.npy")
label_map = np.load("/Final/run/ignore/data/label_map.npy", allow_pickle=True).item()

num_classes = labels.shape[1]  # Get the number of unique classes

# Define a single shared input layer
input_layer = Input(shape=(250, 250, 3), name="input_layer")

recog_backbone = ResNet50(include_top=False, weights="imagenet", input_tensor=input_layer)


for layer in recog_backbone.layers:
    layer._name = f"recog_{layer.name}"  # Prefix layers with "recog_"
for layer in recog_backbone.layers[:-10]:  # Freeze all but the last 10 layers
    layer.trainable = False
num_classes = labels.shape[1]  # Get the number of unique classes

#Face Recognition Backbone
x_recog = Flatten(name="recog_flatten")(recog_backbone.output)
x_recog = Dropout(0.5, name="recog_dropout")(x_recog)  # Increase dropout rate
x_recog = Dense(512, activation="relu", kernel_regularizer=l2(1e-4))(x_recog)  # Add L2 regularization
x_recog = BatchNormalization()(x_recog)  # Add Batch Normalization
x_recog = Dropout(0.5)(x_recog)  # Increase dropout rate
recog_output = Dense(num_classes, activation="softmax", name="face_recognition")(x_recog)

#Landmark Detection Backbone
shared_backbone = EfficientNetV2B0(include_top=False, weights=None, input_tensor=input_layer)
for layer in shared_backbone.layers:
    layer._name = f"shared_{layer.name}"  # Prefix layers with "shared_"

shared_features = shared_backbone.output
# Apply spatial attention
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
        weights = tf.reduce_sum(class_weights * y_true, axis=-1)
        unweighted_loss = K.categorical_crossentropy(y_true, y_pred)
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

initial_learning_rate = 1e-4

lr_schedule = CosineDecayRestarts(
    initial_learning_rate,
    first_decay_steps=10,
    t_mul=2.0,
    m_mul=0.9,
    alpha=1e-6
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

np.save("/Final/run/ignore/data/class_weights.npy", class_weights)
model.compile(
    optimizer=Adam(learning_rate=lr_schedule),
    loss={
        "face_recognition": weighted_categorical_crossentropy(class_weight_tensor),
        "landmarks": "mean_squared_error",
    },
        loss_weights={"face_recognition": 3.0, "landmarks": 2.0},
    metrics={
        "face_recognition": "accuracy",
        "landmarks": "mse",
    },
)
print("Data shape:", data.shape)
print("Landmarks shape:", landmarks.shape)
print("Labels shape:", labels.shape)

# Attach the callback to your training process
visualization_callback = VisualizationCallback(
    model=model,
    data=data,
    landmarks=landmarks,
    labels=labels,
    label_map=label_map,
    sample_index=0,  # Choose a sample index for visualization
)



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
labels_train, labels_val = labels[train_indices], labels[val_indices]
landmarks_train, landmarks_val = landmarks[train_indices], landmarks[val_indices]

# Define separate generators for training and validation
train_generator = custom_data_generator(data_train, labels_train, landmarks_train, batch_size)
val_generator = custom_data_generator(data_val, labels_val, landmarks_val, batch_size)

# Update steps per epoch
steps_per_epoch = len(data_train) // batch_size
validation_steps = len(data_val) // batch_size
tensorboard_callback = TensorBoard(log_dir="ignore/logs", histogram_freq=1, write_graph=True)


# Train the model
model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_generator,
    validation_steps=validation_steps,
    epochs=40,
    callbacks=[tensorboard_callback, early_stopping, visualization_callback]
)
preds = model.predict(data_val)
true_labels = np.argmax(labels_val, axis=1)
pred_labels = np.argmax(preds[0], axis=1)

from sklearn.metrics import classification_report
print(classification_report(true_labels, pred_labels))
# Save the model
model.save("multi_task_model", save_format="tf")
model.save('/Users/ashkeyevli/Desktop/M1 mac/FaceRecProjectt/Final/run/model/multi_task_model')  # Adjust the path as needed