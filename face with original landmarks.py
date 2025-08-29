import cv2
import numpy as np

def load_landmarks(filepath):
    with open(filepath, 'r') as file:
        landmarks = np.array([list(map(float, line.strip().split())) for line in file])
    return landmarks

# Load your image (replace with your image path)
image_path = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\aligned images\\Aaron_Eckhart_3.jpg"
image = cv2.imread(image_path)
# image.resize(250,250)


# Load landmarks from txt file (replace with your txt file path)
landmarks_filepath = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\testset\\Aaron_Eckhart\\Aaron_Eckhart_3_5loc_attri.txt"
landmarks_predictions = load_landmarks(landmarks_filepath)




# Step 1: Identify bounding box
x_min = int(np.min(landmarks_predictions[:, 0]))
y_min = int(np.min(landmarks_predictions[:, 1]))
x_max = int(np.max(landmarks_predictions[:, 0]))
y_max = int(np.max(landmarks_predictions[:, 1]))

# Step 2: Crop the image to the bounding box
cropped_image = image[y_min:y_max, x_min:x_max]

# Now cropped_image is the portion of the image that contains all the landmarks

# If you want to save the cropped image
cv2.imwrite('cropped_image_original.jpg', cropped_image)
