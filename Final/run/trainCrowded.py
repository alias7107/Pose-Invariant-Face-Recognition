import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K
import matplotlib.pyplot as plt


def resize_with_padding(image, target_size=(250, 250)):
    original_height, original_width = image.shape[:2]
    target_width, target_height = target_size

    # Вычисление масштабного коэффициента для сохранения пропорций
    scale = min(target_width / original_width, target_height / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    # Изменение размера изображения с сохранением пропорций
    resized_image = cv2.resize(image, (new_width, new_height))

    # Вычисление отступов для центрирования изображения
    delta_w = target_width - new_width
    delta_h = target_height - new_height
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    # Добавление отступов (padding)
    color = [0, 0, 0]  # Черные отступы
    padded_image = cv2.copyMakeBorder(resized_image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return padded_image, scale, left, top

class VisualizationCallback(tf.keras.callbacks.Callback):
    def __init__(self, model, data, landmarks, sample_index=0):
        self.model = model
        self.data = data
        self.landmarks = landmarks
        self.sample_index = sample_index

    def on_epoch_end(self, epoch, logs=None):
        sample_image = self.data[self.sample_index]
        img_height, img_width = sample_image.shape[:2]

        # Изменение размера изображения с добавлением отступов
        resized_image, scale, pad_x, pad_y = resize_with_padding(sample_image)

        # Подготовка изображения для предсказания
        input_image = resized_image / 255.0  # Нормализация
        input_image = np.expand_dims(input_image, axis=0)

        # Предсказание ландмарков моделью
        _, predicted_landmarks = self.model.predict(input_image)

        # Преобразование предсказанных ландмарков обратно к оригинальному размеру
        predicted_landmarks = predicted_landmarks[0].reshape(-1, 2)
        predicted_landmarks[:, 0] = (predicted_landmarks[:, 0] * (img_width * scale)) - pad_x
        predicted_landmarks[:, 1] = (predicted_landmarks[:, 1] * (img_height * scale)) - pad_y

        sample_true_landmarks = self.landmarks[self.sample_index]

        # Визуализация предсказанных и реальных ландмарков
        fig, ax = plt.subplots(1, figsize=(8, 8))
        ax.imshow(cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB))

        for lx, ly in predicted_landmarks:
            ax.plot(lx, ly, "ro", label="Predicted Landmarks")

        for lx, ly in sample_true_landmarks:
            ax.plot(lx, ly, "go", label="True Landmarks")

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())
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


def load_widerface_annotations(annotation_file, images_dir):
    with open(annotation_file, 'r') as f:
        lines = f.readlines()

    data = []
    bounding_boxes = []
    filenames = []

    i = 0
    while i < len(lines):
        img_filename = lines[i].strip()

        # Проверяем, что следующая строка действительно содержит количество лиц
        if i + 1 < len(lines) and lines[i + 1].strip().isdigit():
            num_faces = int(lines[i + 1].strip())
        else:
            print(f"Ошибка в строке {i + 1}: {lines[i + 1].strip()}")  # Логирование некорректных строк
            i += 1  # Пропускаем эту строку
            continue

        # Проверяем, есть ли хотя бы одно валидное лицо
        valid_image = False
        for j in range(num_faces):
            face_data = list(map(int, lines[i + 2 + j].strip().split()))
            invalid_flag = face_data[8]  # 8-й элемент - это флаг invalid

            if invalid_flag == 0:
                valid_image = True
                break  # Если найдено хотя бы одно валидное лицо, продолжаем обработку изображения

        if not valid_image:
            i += num_faces + 2
            continue  # Пропускаем изображение, если нет валидных лиц

        # Загружаем и обрабатываем изображение только если оно валидное
        img_path = os.path.join(images_dir, img_filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Изображение не найдено: {img_path}")
            i += num_faces + 2
            continue

        img_resized = cv2.resize(img, (500, 500))
        valid_faces = []

        for j in range(num_faces):
            face_data = list(map(int, lines[i + 2 + j].strip().split()))
            bbox = face_data[:4]  # [x1, y1, w, h]
            invalid_flag = face_data[8]

            if invalid_flag == 0:
                valid_faces.append(bbox)

        data.append(img_resized)
        filenames.append(img_filename)
        bounding_boxes.append(valid_faces)

        i += num_faces + 2

    return np.array(data), bounding_boxes, filenames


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
widerface_data, widerface_bboxes, widerface_filenames = load_widerface_annotations(annotation_file, images_dir)
print(f"Загружено {len(widerface_data)} изображений")
np.save("/Final/run/ignore/data/croded_widerface_data.npy", widerface_data)
np.save("/Final/run/ignore/data/crowded_widerface_bboxes.npy", np.array(widerface_bboxes, dtype=object))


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

val_data, val_bboxes, val_filenames = load_widerface_annotations(val_annotation_file, val_images_dir)
np.save("/Final/run/ignore/data/croded_val_data.npy", val_data)
np.save("/Final/run/ignore/data/croded_val_bboxes.npy", np.array(widerface_bboxes, dtype=object))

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
    data=val_data,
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
