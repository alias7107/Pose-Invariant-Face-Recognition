import os
import shutil
import random

# Paths to your dataset and the new base folder
dataset_path = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\images"
test_base_path = "C:\\Users\\User\\Desktop\\face rec\\Diploma\\data\\cplfw\\testset"

if not os.path.exists(test_base_path):
    os.makedirs(test_base_path)

# Step 1: Get list of all folders in dataset directory
labels = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]

# Getting the list of folders that have exactly 3 .jpg files
valid_labels = []
total_valid_files = 0

for label in labels:
    label_path = os.path.join(dataset_path, label)
    jpg_files = [f for f in os.listdir(label_path) if f.endswith('.jpg')]

    if len(jpg_files) == 3:
        valid_labels.append(label)
        total_valid_files += 3

# Calculate 20% of the total valid dataset
max_test_files = int(0.20 * total_valid_files)

# Shuffle the valid_labels list to randomize the selection process
random.shuffle(valid_labels)

test_files_count = 0

# Step 2: Iterate over each folder randomly
for label in valid_labels:
    label_path = os.path.join(dataset_path, label)
    test_label_path = os.path.join(test_base_path, label)

    jpg_files = [f for f in os.listdir(label_path) if f.endswith('.jpg')]

    # Step 3 & 4: If folder contains exactly 3 .jpg files, create a new folder and move one file
    if len(jpg_files) == 3 and test_files_count < max_test_files:
        if not os.path.exists(test_label_path):
            os.makedirs(test_label_path)

        # Select one jpg file randomly to move to the test set
        random_file = random.choice(jpg_files)
        shutil.move(os.path.join(label_path, random_file), os.path.join(test_label_path, random_file))
        test_files_count += 1

        # Step 6: If size of test folder exceeds 20% of the total number of valid files, stop moving files
        if test_files_count >= max_test_files:
            break
