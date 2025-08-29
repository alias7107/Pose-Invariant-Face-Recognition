import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import tensorflow.keras.backend as K

model_path = "/Final/run/ignore/multi_task_model_crowded"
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
# Функция для генерации случайного цвета
def get_random_color():
    return tuple(np.random.randint(0, 255, size=3).tolist())


def preprocess_image(image):
    image_resized = cv2.resize(image, (250, 250))  # Приведение к нужному размеру
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)  # Перевод в RGB
    image_batch = np.expand_dims(image_rgb, axis=0)  # Добавление размерности батча
    return image_batch


# Функция для обработки изображения и распознавания всех лиц
def recognize_faces(image_path):
    original_image = cv2.imread(image_path)
    preprocessed_image = preprocess_image(original_image)

    # Размеры изображения
    height, width = original_image.shape[:2]

    # Предсказание от модели
    recognition_output, landmarks_output = model.predict(preprocessed_image)

    results = []

    for i in range(len(landmarks_output)):
        landmarks = (landmarks_output[i] * [width, height]).astype(int)

        # Проверка, находятся ли ландмарки внутри изображения
        valid_landmarks = []
        for (lx, ly) in landmarks:
            if 0 <= lx < width and 0 <= ly < height:
                valid_landmarks.append((lx, ly))
            else:
                print(f"Landmark ({lx}, {ly}) is out of bounds. Image({width}, {height}).")

        if not valid_landmarks:
            print(f"No valid landmarks detected for face {i}. Skipping.")
            continue

        x_min = np.min([pt[0] for pt in valid_landmarks])
        y_min = np.min([pt[1] for pt in valid_landmarks])
        x_max = np.max([pt[0] for pt in valid_landmarks])
        y_max = np.max([pt[1] for pt in valid_landmarks])

        identity = np.argmax(recognition_output[i])

        results.append({
            'bbox': (x_min, y_min, x_max - x_min, y_max - y_min),
            'identity': identity,
            'landmarks': valid_landmarks
        })

        color = (0, 0, 255)

        # Отрисовка bounding box и валидных ландмарков
        cv2.rectangle(original_image, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(original_image, f'ID: {identity}', (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        for (lx, ly) in valid_landmarks:
            cv2.circle(original_image, (lx, ly), 5, (0, 255, 0), -1)  # Зелёные точки

    cv2.imshow('Detected Faces', original_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return results


# Запуск функции на изображении
image_path = '/Users/ashkeyevli/Desktop/diplom/augmentedimages2/Rick_Santorum/Rick_Santorum_1_aug_0.jpg'
recognized_faces = recognize_faces(image_path)
print("Recognized Faces:", recognized_faces)
