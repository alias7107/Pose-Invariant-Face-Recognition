import os
import random
import shutil

import os
import random
import shutil
# Define the folder path containing the files
folder_path = 'C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\images'  # Replace with the actual folder path
num_folders = 4

# Define the total number of elements and the number of folders
total_files = 23304
num_folders = 4

# Create folders if they don't exist
for i in range(1, num_folders + 1):
    folder_name = f'Folder{i}'
    os.makedirs(folder_name, exist_ok=True)

# Get a list of all files
files = os.listdir(folder_path)

# Randomly shuffle the list of files
random.shuffle(files)

# Distribute the files
files_per_folder = total_files // num_folders
for i in range(num_folders):
    start_idx = i * files_per_folder
    end_idx = (i + 1) * files_per_folder if i < num_folders - 1 else None
    folder_name = f'Folder{i + 1}'

    for file_name in files[start_idx:end_idx]:
        if file_name.endswith(".jpg"):
            source_file = file_name
            destination_folder = folder_name
            shutil.move(os.path.join(folder_path, source_file), destination_folder)
        else:
            source_file = file_name
            destination_folder = folder_name
            os.remove(os.path.join(folder_path, source_file))
