import os
import shutil
import random

# Set random seed for reproducibility
random.seed(42)

# Define paths
SOURCE_DIR = r"E:\Nelanka\Dataset"
TARGET_DIR = r"E:\Nelanka\data"

# Categories
CATEGORIES = ["Damaged Bags", "Good Bags", "No Bags"]

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

def main():
    print("Starting dataset splitting process...")
    
    # Check source dir
    if not os.path.exists(SOURCE_DIR):
        print(f"Error: Source directory {SOURCE_DIR} does not exist.")
        return

    # Clean target directories if they exist, or create them
    if os.path.exists(TARGET_DIR):
        print(f"Cleaning existing target directory: {TARGET_DIR}")
        shutil.rmtree(TARGET_DIR)
    
    # Create target structure
    splits = ["train", "val", "test"]
    for split in splits:
        for cat in CATEGORIES:
            os.makedirs(os.path.join(TARGET_DIR, split, cat), exist_ok=True)

    # Process each category
    for cat in CATEGORIES:
        cat_dir = os.path.join(SOURCE_DIR, cat)
        if not os.path.exists(cat_dir):
            print(f"Warning: Category directory {cat_dir} does not exist. Skipping.")
            continue

        # Get all image files
        valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        files = [f for f in os.listdir(cat_dir) if f.lower().endswith(valid_extensions)]
        
        # Shuffle files
        random.shuffle(files)
        
        total_files = len(files)
        if total_files == 0:
            print(f"No valid images found in {cat_dir}.")
            continue

        # Calculate split indices
        train_end = int(total_files * TRAIN_RATIO)
        val_end = train_end + int(total_files * VAL_RATIO)

        train_files = files[:train_end]
        val_files = files[train_end:val_end]
        test_files = files[val_end:]

        # Edge case handling: ensure each split has at least one file if total > 2
        if len(train_files) == 0 and total_files > 0:
            train_files = files[:1]
            val_files = files[1:min(2, total_files)]
            test_files = files[min(2, total_files):]
        
        # Log split sizes
        print(f"Category '{cat}': Total={total_files} | Train={len(train_files)} | Val={len(val_files)} | Test={len(test_files)}")

        # Helper to copy files
        def copy_files(file_list, split_name):
            dest_dir = os.path.join(TARGET_DIR, split_name, cat)
            for f in file_list:
                src_path = os.path.join(cat_dir, f)
                dst_path = os.path.join(dest_dir, f)
                shutil.copy2(src_path, dst_path)

        copy_files(train_files, "train")
        copy_files(val_files, "val")
        copy_files(test_files, "test")

    print("Dataset splitting completed successfully!")

if __name__ == "__main__":
    main()
