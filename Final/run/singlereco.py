from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import cv2
import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K



def preprocess_image(image_path, image_size=(250, 250)):
    # Read the image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    image = cv2.resize(image, image_size)  # Resize to match the model's input
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image


def visualize_predictions(image_path, landmarks, label):
    import cv2
    import matplotlib.patches as patches

    # Load and prepare the image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(1, figsize=(10, 10))
    ax.imshow(image)

    # Draw bounding box
    # x, y, w, h = bounding_box
    # rect = patches.Rectangle((x, y), w, h, linewidth=2, edgecolor="blue", facecolor="none")
    # ax.add_patch(rect)

    # Plot landmarks
    for (lx, ly) in landmarks:
        ax.plot(lx, ly, "ro")

    # Add the label to the plot
    # ax.text(landmarks[0], landmarks[1] - 10, f"Label: {label}", color="blue", fontsize=12, weight="bold")
    print(label)

    plt.axis("off")
    plt.show()

class_weights = np.load("/Final/run/ignore/data/class_weights.npy", allow_pickle=True).item()
model_path = "/Final/run/ignore/multi_task_model"
label_map = np.load("/Final/run/ignore/data/label_map.npy", allow_pickle=True).item()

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
model = load_model(model_path, custom_objects= custom_objects)

# Path to the test image
image_path = '/Users/ashkeyevli/Desktop/diplom/augmentedimages2/Rick_Santorum/Rick_Santorum_1_aug_0.jpg'  # Replace with the path to your test image
input_image = preprocess_image(image_path)

# Get predictions from the model
face_recognition, landmarks = model.predict(input_image)

# Process outputs
# bounding_box = bounding_box[0]  # Remove batch dimension
landmarks = landmarks[0].reshape(-1, 2)  # Remove batch dimension and reshape landmarks
predicted_class_index = np.argmax(face_recognition[0])  # Get the class with the highest probability

# Map the predicted class index to the corresponding label
predicted_label = [key for key, value in label_map.items() if value == predicted_class_index]
predicted_label = predicted_label[0] if predicted_label else "Unknown"

# Visualize the predictions
visualize_predictions(image_path, landmarks, predicted_label)
print("Face Recognition Probabilities:", predicted_class_index)