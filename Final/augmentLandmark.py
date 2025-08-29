import os
import cv2
import numpy as np
from albumentations import Compose, HorizontalFlip, Rotate, ShiftScaleRotate, RandomBrightnessContrast
from mtcnn.mtcnn import MTCNN


# Define the augmentations
def get_augmentation():
    return Compose([
        HorizontalFlip(p=0.5),
        Rotate(limit=15, p=0.5),  # Rotate up to 15 degrees
        ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5),
        RandomBrightnessContrast(p=0.2),
    ])


# Function to save landmarks
def save_landmarks(landmark_file, landmarks):
    with open(landmark_file, "w") as f:
        for x, y in landmarks:
            f.write(f"{int(x)} {int(y)}\n")


# Main processing function
def process_dataset_with_mtcnn(base_path):
    detector = MTCNN()  # Initialize MTCNN for landmark detection
    augmentation = get_augmentation()

    for folder_name in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder_name)

        if os.path.isdir(folder_path):
            for file_name in os.listdir(folder_path):
                if file_name.endswith(".jpg"):
                    image_path = os.path.join(folder_path, file_name)
                    image = cv2.imread(image_path)

                    # Apply augmentation multiple times
                    for i in range(3):  # Apply augmentation 3 times per image
                        augmented = augmentation(image=image)['image']

                        # Detect landmarks on augmented image using MTCNN
                        detections = detector.detect_faces(augmented)
                        if detections:
                            keypoints = detections[0]['keypoints']
                            landmarks = np.array([
                                [keypoints['left_eye'][0], keypoints['left_eye'][1]],
                                [keypoints['right_eye'][0], keypoints['right_eye'][1]],
                                [keypoints['nose'][0], keypoints['nose'][1]],
                                [keypoints['mouth_left'][0], keypoints['mouth_left'][1]],
                                [keypoints['mouth_right'][0], keypoints['mouth_right'][1]]
                            ])

                            # Save the augmented image and landmarks
                            new_image_name = f"{os.path.splitext(file_name)[0]}_aug_{i}.jpg"
                            new_landmark_name = f"{os.path.splitext(file_name)[0]}_aug_{i}_landmarks.txt"
                            cv2.imwrite(os.path.join(folder_path, new_image_name), augmented)
                            save_landmarks(os.path.join(folder_path, new_landmark_name), landmarks)

                            print(f"Saved: {new_image_name}, {new_landmark_name}")


# Paths
base_path = "/Users/ashkeyevli/Desktop/diplom/crowdedFaces/faces"  # Path to your dataset

# Run the processing
process_dataset_with_mtcnn(base_path)
