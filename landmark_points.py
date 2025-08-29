import cv2
import matplotlib.pyplot as plt

# Load the image where landmarks are to be applied.
image_path = "/Users/ashkeyevli/Desktop/diplom/imagesAugmented/Martin_Scorsese/Martin_Scorsese_2_aug_2.jpg" # specify your image path
image = cv2.imread(image_path)

# Check if image is loaded
if image is None:
    print("Could not read input image")
    exit()

# Convert color from BGR to RGB (because OpenCV uses BGR by default and matplotlib uses RGB)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Example landmarks points, they are usually provided as (x, y) coordinates.
# These could be points for features such as eyes, nose, mouth, etc.
# You should replace these with your actual landmark points.
landmarks = [
    (143, 109),  # example point 1
    (176, 113),  # example point 2
    (174, 133),  # example point 2
    (143, 162),  # example point 2
    (170, 166),  # example point 2
    # ... add all landmark points here
]






# Draw the landmarks on the image
for point in landmarks:
    cv2.circle(image, point, 1, (255, 0, 0), -1)  # you can change the color and size of the circle as you like

# If you want to visualize the image you can use plt from matplotlib


# Save the new image
output_path = "/Users/ashkeyevli/Desktop/diplom/FaceRecProjectt"
image_with_landmarks = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # convert back to BGR before saving
cv2.imwrite(output_path, image_with_landmarks)

print(f"Image saved at {output_path}")