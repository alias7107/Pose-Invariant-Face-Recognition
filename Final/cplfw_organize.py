import os
import shutil
import re


def organize_files_by_name(base_path):
    # Iterate over all files in the base directory
    for file_name in os.listdir(base_path):
        # Full path of the current file
        full_file_path = os.path.join(base_path, file_name)

        # Skip directories, only process files
        if os.path.isfile(full_file_path) and (file_name.endswith(".jpg") or file_name.endswith(".txt")):
            # Extract prefix until the first number occurs
            match = re.match(r"^(.*?)[0-9]", file_name)
            if match:
                prefix = match.group(1).rstrip('_')  # Remove trailing underscore if present
            else:
                prefix = file_name  # Use full name if no number is found

            # Create the target folder path
            target_folder = os.path.join(base_path, prefix)

            # Create the target folder if it doesn't exist
            if not os.path.exists(target_folder):
                os.makedirs(target_folder)

            # Move the file to the corresponding folder
            shutil.move(full_file_path, os.path.join(target_folder, file_name))


# Replace with the path to your directory containing the images and text files
base_path = "/Users/ashkeyevli/Desktop/diplom/cplfw/images"
organize_files_by_name(base_path)
print("Files have been organized into folders!")
