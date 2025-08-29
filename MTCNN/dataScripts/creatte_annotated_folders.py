import os
import shutil
import re

# Specify the directory you want to organize
directory_to_organize = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\FaceRecProjectt\\MTCNN\\Folder4"
destination ="C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\images"

# Function to extract the person's name from the filename, ignoring trailing numbers
def extract_name(filename):
    # This regular expression matches any character until it encounters a digit.
    match = re.match(r'^(.*?)(?=_?\d)', filename)
    if match:
        return match.group(1)  # Return the name without trailing underscores and numbers
    return None  # If there's no match, something is wrong with the filename format

# Get all files in the specified directory
files = [f for f in os.listdir(directory_to_organize) if os.path.isfile(os.path.join(directory_to_organize, f))]

# Create directories based on names and move files
for filename in files:
    # Check if it's an image or landmark file
    if filename.endswith('.jpg') or filename.endswith('_landmarks.txt'):
        person_name = extract_name(filename)
        if person_name:
            # Define the new directory path based on the person's name
            new_directory_path = os.path.join(directory_to_organize, person_name)
            # Create the directory if it doesn't exist
            if not os.path.exists(new_directory_path):
                os.makedirs(new_directory_path)
            # Move the file
            shutil.move(os.path.join(directory_to_organize, filename), os.path.join(new_directory_path, filename))

print("Files have been organized.")
