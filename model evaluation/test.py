import os
import pickle

import cv2
from keras import models
import numpy as np
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical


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
                annotation_file = os.path.join(folder_path, basename + 'landmarks.txt')
                if file.endswith(".jpg") and os.path.exists(annotation_file):
                    # Read the image
                    image = cv2.imread(os.path.join(folder_path, file))
                    image = cv2.resize(image, (224, 224))
                    data.append(image)

                    # Read the annotation
                    with open(annotation_file, 'r') as file:
                        landmarks = np.array([list(map(float, line.strip().split())) for line in file])
                    full_name_labels.append(folder_name)
                    landmark_labels.append(landmarks)

    # Encode face_recognition_labels
    print(full_name_labels)
    le = LabelEncoder()
    full_name_labels = le.fit_transform(full_name_labels)
    full_name_labels = to_categorical(full_name_labels)
    # Save the label encoder
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    return np.array(data), np.array(landmark_labels), full_name_labels


# Load the trained model
model = models.load_model("/Users/ashkeyevli/Desktop/diplom/FaceRecProjectt/resnet/models/multi_task_model.h5")
# load_data("C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\images")
# Read the image
image_path = "/Users/ashkeyevli/Desktop/diplom/images/Bill_Frist/Bill_Frist_1.jpg"
image = cv2.imread(image_path)


# Resize the image to the size your model expects
image = cv2.resize(image, (224, 224))


# Expand the dimensions of the image to match the input shape of your model
image = np.expand_dims(image, axis=0)

# Get predictions from the model
predictions = model.predict(image)

# Process the outputs - This would depend on the structure of your model
landmarks_predictions = predictions[0]  # Assuming this is where landmarks are
face_recognition_predictions = predictions[1]  # Assuming this is where face recognition results are

# Assuming landmarks_predictions have shape (1, 10) where every two values represent x and y coordinates of a landmark
if landmarks_predictions.size == 10:  # For 5 landmarks
    landmarks_predictions = landmarks_predictions.reshape((5, 2))
elif landmarks_predictions.size == 4:  # For 2 landmarks
    landmarks_predictions = landmarks_predictions.reshape((2, 2))
else:
    raise ValueError("Unexpected landmarks_predictions size:", landmarks_predictions.size)

# If you need to scale the landmarks back to original size
# original_height, original_width = ... (You need to specify these values)
# scale_x = original_width / 224
# scale_y = original_height / 224
# landmarks_predictions[:, 0] *= scale_x
# landmarks_predictions[:, 1] *= scale_y

# Draw landmarks on the image
for coord_pair in landmarks_predictions:
    x,y = coord_pair
    cv2.circle(image[0], (int(x), int(y)), 3, (0, 255, 0), -1)

# Find the bounding box to crop the ROI
x_min = int(np.min(landmarks_predictions[:, 0]))
x_max = int(np.max(landmarks_predictions[:, 0]))
y_min = int(np.min(landmarks_predictions[:, 1]))
y_max = int(np.max(landmarks_predictions[:, 1]))

# Crop the ROI
roi = image[0][y_min:y_max, x_min:x_max]
cv2.imwrite("ior.jpg", image[0])


# Save the ROI (optional)
cv2.imwrite("roi.jpg", roi)

# Get the recognized class
recognized_class = np.argmax(face_recognition_predictions)
# Load the label encoder
with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# ... (your existing testing code)

# Assuming recognized_class is the ID of the recognized class

# Get the label from the ID
recognized_label = le.inverse_transform([recognized_class])[0]

print(f"Recognized Label: {recognized_label}")
# Now recognized_class contains the ID of the recognized class, you can use this to get the label
