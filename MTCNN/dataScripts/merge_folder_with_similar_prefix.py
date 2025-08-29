import os
import shutil
import re

# Specify the directory you want to organize
directory_to_organize = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\FaceRecProjectt\\MTCNN\\Folder1"

# Function to get the base folder name without trailing digits
def get_base_folder_name(folder_name):
    # This regular expression matches any character until it encounters a digit followed by an underscore or the end.
    match = re.match(r'^(.*?)(_\d+)?$', folder_name)
    if match:
        return match.group(1)  # Return the base folder name without trailing digits and underscore
    return None  # If there's no match, return None

# List all the folders in the specified directory
folders = [d for d in os.listdir(directory_to_organize) if os.path.isdir(os.path.join(directory_to_organize, d))]

# Create a mapping from base folder names to folders with trailing digits
folder_mapping = {}
for folder in folders:
    base_folder_name = get_base_folder_name(folder)
    if base_folder_name:
        if base_folder_name not in folder_mapping:
            folder_mapping[base_folder_name] = []
        folder_mapping[base_folder_name].append(folder)

# Move the files from the digit folders to the base folder and remove the digit folders
for base_folder, digit_folders in folder_mapping.items():
    # Ensure there is a target base folder
    base_folder_path = os.path.join(directory_to_organize, base_folder)
    if not os.path.exists(base_folder_path):
        os.makedirs(base_folder_path)

    for digit_folder in digit_folders:
        # Skip the base folder itself
        if digit_folder == base_folder:
            continue

        digit_folder_path = os.path.join(directory_to_organize, digit_folder)
        # Move all files from the digit folder to the base folder
        for filename in os.listdir(digit_folder_path):
            shutil.move(os.path.join(digit_folder_path, filename), os.path.join(base_folder_path, filename))

        # Remove the now-empty digit folder
        os.rmdir(digit_folder_path)

print("Folders have been merged and empty folders have been removed.")
