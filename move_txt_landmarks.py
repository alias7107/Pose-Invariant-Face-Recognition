import os

# Specify the paths to the folders
import shutil

image_folder_path = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\testset"
text_folder_path = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\images"
labels = [d for d in os.listdir(image_folder_path) if os.path.isdir(os.path.join(image_folder_path, d))]
# Iterate through each folder in the image folder
for label in labels:
    image_label_path = os.path.join(image_folder_path, label)
    text_label_path = os.path.join(text_folder_path, label)
    image_file = os.listdir(image_label_path)[0]
    image_file_name = os.path.splitext(image_file)[0]
    all_original_set_files = os.listdir(text_label_path)
    for file in all_original_set_files:
        if image_file_name in file:
            shutil.move(os.path.join(text_label_path, file), image_label_path)
            print("succcess")