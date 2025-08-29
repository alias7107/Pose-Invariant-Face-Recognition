import os

import cv2
from mtcnn.mtcnn import MTCNN
from PIL import Image

# Directory containing the images
base_dir = 'C:\\Users\\User\\Desktop\\face rec\\Diploma\\FaceRecProjectt\\MTCNN\\Folder4'

# Initialize the MTCNN detector
detector = MTCNN()

no_faces_detected = []

for image_name in os.listdir(base_dir):
    if image_name.endswith(".jpg"):  # You can add other formats too: or image_name.endswith(".png") etc.
        image_path = os.path.join(base_dir, image_name)
        img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)

        try:
            # Detect face
            faces = detector.detect_faces(img)
            if faces:
                # Get the landmarks for the first detected face
                landmarks = faces[0]['keypoints']

                # Prepare landmarks in required format
                formatted_landmarks = [
                    f"{landmarks['left_eye'][0]} {landmarks['left_eye'][1]}",
                    f"{landmarks['right_eye'][0]} {landmarks['right_eye'][1]}",
                    f"{landmarks['nose'][0]} {landmarks['nose'][1]}",
                    f"{landmarks['mouth_left'][0]} {landmarks['mouth_left'][1]}",
                    f"{landmarks['mouth_right'][0]} {landmarks['mouth_right'][1]}"
                ]

                # Save to a file
                landmarks_filename = os.path.splitext(image_name)[0] + '_landmarks.txt'
                if not os.path.exists(landmarks_filename):
                    with open(os.path.join(base_dir, landmarks_filename), 'w') as f:
                        for line in formatted_landmarks:
                            f.write(line + '\n')

            else:
                no_faces_detected.append(image_name)
        except:
            no_faces_detected.append(image_name)

# Save images with no faces detected to noFaces.txt
with open(os.path.join(base_dir, 'noFaces.txt'), 'w') as f:
    for image_name in no_faces_detected:
        f.write(image_name + '\n')

print("Landmarks extraction and no faces detection completed.")
