import os
import random
import shutil

# Path of your dataset folder
source_folder = "dataset/Damage"

# Output folders
train_folder = "dataset/train_damage"
test_folder = "dataset/test_damage"

# Create folders if they don't exist
os.makedirs(train_folder, exist_ok=True)
os.makedirs(test_folder, exist_ok=True)

# Get list of files
files = os.listdir(source_folder)

# Shuffle files randomly
random.shuffle(files)

# Split index (80%)
split_index = int(len(files) * 0.8)

train_files = files[:split_index]
test_files = files[split_index:]

# Move files to train folder
for file in train_files:
    shutil.move(os.path.join(source_folder, file),
                os.path.join(train_folder, file))

# Move files to test folder
for file in test_files:
    shutil.move(os.path.join(source_folder, file),
                os.path.join(test_folder, file))

print("Dataset split completed!")
print(f"Training files: {len(train_files)}")
print(f"Testing files: {len(test_files)}")