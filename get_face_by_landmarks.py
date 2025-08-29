import cv2
import numpy as np
from mtcnn import MTCNN

def load_landmarks(filepath):
    with open(filepath, 'r') as file:
        landmarks = np.array([list(map(float, line.strip().split())) for line in file])
    return landmarks

# Load your image (replace with your image path)
image_path = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\testset\\Aaron_Eckhart\\Aaron_Eckhart_3.jpg"
image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
detector = MTCNN()
face = detector.detect_faces(image)
face = face[0]
landmarks = face['keypoints']
x, y, width, height = face['box']
cropped_face = image[y:y+height, x:x+width]
for key, point in landmarks.items():
        cv2.circle(cropped_face, point, 2, (0, 255, 0), 2)
cv2.imwrite('cropped_image.jpg', cropped_face)

# # Load landmarks from txt file (replace with your txt file path)
# landmarks_filepath = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\images\\Aaron_Guiel\\Aaron_Guiel_1_5loc_attri.txt"
# landmarks_predictions = load_landmarks(landmarks_filepath)



#
# # Step 1: Identify bounding box
# x_min = int(np.min(landmarks_predictions[:, 0]))
# y_min = int(np.min(landmarks_predictions[:, 1]))
# x_max = int(np.max(landmarks_predictions[:, 0]))
# y_max = int(np.max(landmarks_predictions[:, 1]))
#
# # Step 2: Crop the image to the bounding box
# cropped_image = image[y_min:y_max, x_min:x_max]
#
# # Now cropped_image is the portion of the image that contains all the landmarks
#
# # If you want to save the cropped image
