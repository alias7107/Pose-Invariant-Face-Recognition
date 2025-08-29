import os

import cv2
import numpy as np

folder_path = "/Users/ashkeyevli/Desktop/diplom/images"

def create_augmentedphoto(img_path):
    # Load an image using OpenCV
    image = cv2.imread(img_path)

    # Resize the image
    new_height, new_width = 200, 200  # Define the new dimensions
    resized_image = cv2.resize(image, (new_width, new_height))

    # Horizontal Flipping
    flipped_image = cv2.flip(resized_image, 1)  # 1 for horizontal flip, 0 for vertical flip, -1 for both

    # Brightness and Contrast Adjustment
    alpha = 1.2  # Adjust brightness (1.0 is the original)
    beta = 25  # Adjust contrast (0 is the original)
    adjusted_image = cv2.convertScaleAbs(flipped_image, alpha=alpha, beta=beta)

    # Gaussian Noise
    mean = 10  # Mean of the noise
    stddev = 15  # Standard deviation of the noise
    noise = np.random.normal(mean, stddev, adjusted_image.shape).astype(np.uint8)
    noisy_image = cv2.add(adjusted_image, noise)

    index = img_path.rfind(".jpg")
    if index != -1:
        file_path_without_extension = img_path[:index]
        cv2.imwrite(file_path_without_extension + "augmented.jpg", noisy_image)




label = 0
for name in os.listdir(folder_path):
    for img_filename in os.listdir(os.path.join(folder_path, name)):
        img_path = os.path.join(folder_path, name, img_filename)
        if img_filename.endswith(".jpg") and "augmented" not in img_filename:
            create_augmentedphoto(img_path)




