import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K
import matplotlib.pyplot as plt

class VisualizationCallback(tf.keras.callbacks.Callback):
    def __init__(self, model, data, landmarks, sample_index=0):
        self.model = model
        self.data = data
        self.landmarks = landmarks
        self.sample_index = sample_index

    def on_epoch_end(self, epoch, logs=None):
        show_index = 1
        sample_image = self.data[self.sample_index]
        sample_true_landmarks = self.landmarks[self.sample_index]
        pred_landmarks = self.model.predict(np.expand_dims(sample_image, axis=0))

        pred_landmarks = pred_landmarks[0].reshape(-1, 2)  # Reshape to (5, 2)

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

model_path = "/Final/run/ignore/multi_task_model"
class_weights = np.load("/Final/run/ignore/data/class_weights.npy", allow_pickle=True).item()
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

custom_loss = weighted_categorical_crossentropy(class_weight_tensor)
# Custom losses dictionary
custom_objects = {
    'loss_fn': custom_loss,  # Register the weighted categorical crossentropy
}
# Загрузка модели
model = load_model(model_path, custom_objects= custom_objects)



def extract_faces_and_predict_landmarks(image, bounding_boxes):
    faces = []
    predicted_landmarks = []

    img_height, img_width = image.shape[:2]  # Размеры изображения

    for bbox in bounding_boxes:
        x1, y1, w, h = bbox

        # Проверка на выход за границы изображения
        if x1 < 0 or y1 < 0 or x1 + w > img_width or y1 + h > img_height:
            print(f"Bounding box выходит за границы изображения: {bbox}")
            continue

        face = image[y1:y1 + h, x1:x1 + w]

        # Проверка на пустое изображение
        if face.size == 0:
            print(f"Пустое изображение для bounding box: {bbox}")
            continue

        face_resized = cv2.resize(face, (250, 250))
        face_input = np.expand_dims(face_resized, axis=0)

        # Используем вашу модель для предсказания ландмарков
        _, landmarks_pred = model.predict(face_input)

        # Преобразуем ландмарки обратно к оригинальному размеру лица
        landmarks_rescaled = landmarks_pred[0] * [w, h]
        landmarks_rescaled += [x1, y1]  # Смещаем относительно позиции лица

        faces.append(face_resized)
        predicted_landmarks.append(landmarks_rescaled)

    return np.array(faces), np.array(predicted_landmarks)


# Пути к аннотациям и изображениям
annotation_file = '/Users/ashkeyevli/Downloads/wider_face_split/wider_face_train_bbx_gt.txt'
images_dir = '/Users/ashkeyevli/Downloads/WIDER_train/images'
widerface_data = np.load("/Final/run/ignore/data/croded_widerface_data.npy")
widerface_bboxes = np.load("/Final/run/ignore/data/crowded_widerface_bboxes.npy", allow_pickle=True)


# Замораживаем все слои, связанные с face recognition
for layer in model.layers:
    if 'recog_' in layer.name or 'face_recognition' in layer.name:
        layer.trainable = False

# Размораживаем слои, связанные с ландмарками
for layer in model.layers:
    if 'landmark_' in layer.name or 'landmarks' in layer.name:
        layer.trainable = True



widerface_faces = []
widerface_landmarks = []

for img, bboxes in zip(widerface_data, widerface_bboxes):
    faces, landmarks = extract_faces_and_predict_landmarks(img, bboxes)
    widerface_faces.extend(faces)
    widerface_landmarks.extend(landmarks)

widerface_faces = np.array(widerface_faces)
widerface_landmarks = np.array(widerface_landmarks)



val_annotation_file = '/Users/ashkeyevli/Downloads/wider_face_split/wider_face_val_bbx_gt.txt'
val_images_dir = '/Users/ashkeyevli/Downloads/WIDER_val/images'

val_data = np.load("/Final/run/ignore/data/croded_val_data.npy")
val_bboxes = np.load("/Final/run/ignore/data/croded_val_bboxes.npy", allow_pickle=True)


val_faces = []
val_landmarks = []

for img, bboxes in zip(val_data, val_bboxes):
    faces, landmarks = extract_faces_and_predict_landmarks(img, bboxes)
    val_faces.extend(faces)
    val_landmarks.extend(landmarks)

val_faces = np.array(val_faces)
val_landmarks = np.array(val_landmarks)


def widerface_data_generator(faces, landmarks, num_classes, batch_size):
    while True:
        for i in range(0, len(faces), batch_size):
            x_batch = faces[i:i + batch_size]

            # Фиктивные метки для идентификации
            y_labels = np.zeros((len(x_batch), num_classes))

            y_landmarks = landmarks[i:i + batch_size]

            yield x_batch, {
                "face_recognition": y_labels,
                "landmarks": y_landmarks
            }

visualization_callback = VisualizationCallback(
    model=model,
    data=val_faces,
    landmarks=val_landmarks,
    sample_index=0,  # Choose a sample index for visualization
)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss={
        "face_recognition": "categorical_crossentropy",  # Поскольку метки фиктивные
        "landmarks": "mean_squared_error"
    },
    loss_weights={"face_recognition": 0.1, "landmarks": 2.0},  # Минимальный вес для идентификации
    metrics={
        "face_recognition": "accuracy",
        "landmarks": "mse"
    }
)

# Обучение модели
batch_size = 64
steps_per_epoch = len(widerface_faces) // batch_size
validation_steps = len(val_faces) // batch_size

model.fit(
    widerface_data_generator(widerface_faces, widerface_landmarks, num_classes=3918, batch_size=batch_size),
    steps_per_epoch=steps_per_epoch,
    validation_data=widerface_data_generator(val_faces, val_landmarks, num_classes=3918, batch_size=batch_size),
    validation_steps=validation_steps,
    callbacks=[visualization_callback],
    epochs=20
)

model.save("multi_task_model_crowded", save_format="tf")
