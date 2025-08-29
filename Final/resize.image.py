import os
import cv2

def resize_images_in_folder(folder_path, output_size=(250, 250)):
    """
    Recursively resizes all images in the given folder to the specified size using OpenCV.

    :param folder_path: Path to the folder containing images.
    :param output_size: Tuple specifying the target size (width, height).
    """
    for root, _, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                # Read the image using OpenCV
                img = cv2.imread(file_path)

                # Check if the file is a valid image
                if img is not None:
                    # Resize the image
                    resized_img = cv2.resize(img, output_size)

                    # Save the resized image (overwrite the original)
                    cv2.imwrite(file_path, resized_img)
                    print(f"Resized: {file_path}")
                else:
                    print(f"Skipped (not an image): {file_path}")

            except Exception as e:
                print(f"Error processing {file_path}: {e}")

if __name__ == "__main__":
    folder_path = "/Users/ashkeyevli/Desktop/diplom/crowdedFaces/faces/chris evans"
    resize_images_in_folder(folder_path)