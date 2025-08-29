import os
import shutil

# Specify the directory you want to organize
directory_to_organize = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\FaceRecProjectt\\MTCNN\\Folder4"
no_faces_file = os.path.join(directory_to_organize, "noFaces.txt")
no_faces_folder = os.path.join(directory_to_organize, "noFaces")

# Create the noFaces folder if it does not exist
if not os.path.exists(no_faces_folder):
    os.makedirs(no_faces_folder)

# Read the list of files from noFaces.txt
with open(no_faces_file, 'r') as file:
    no_faces_list = file.read().splitlines()

# Function to move jpg files listed in noFaces.txt to the noFaces folder
def move_files_to_no_faces(root_folder):
    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if file.endswith('.jpg') and file in no_faces_list:
                source_path = os.path.join(root, file)
                destination_path = os.path.join(no_faces_folder, file)
                shutil.move(source_path, destination_path)
                print(f"Moved {file} to noFaces folder.")

# Start the process
move_files_to_no_faces(directory_to_organize)

print("Process completed.")
