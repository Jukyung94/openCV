import shutil
from pathlib import Path
import random

# Paths
roboflow_source = Path(r"c:\Users\Jukyung\Downloads\My First Project.yolov8 (1)\train")
dataset_dir = Path(r"c:\Users\Jukyung\Dev\openCV\dataset")

images_source = roboflow_source / "images"
labels_source = roboflow_source / "labels"

print("="*60)
print("Copying Roboflow Dataset")
print("="*60)

# Get all image files
all_images = sorted([f for f in images_source.glob("*") if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
print(f"\nFound {len(all_images)} images")

# Create indices for splitting (10 train, 2 val, 2 test)
indices = list(range(len(all_images)))
random.seed(42)
random.shuffle(indices)

train_idx = indices[:10]
val_idx = indices[10:12]
test_idx = indices[12:14]

splits = {
    'train': train_idx,
    'val': val_idx,
    'test': test_idx
}

# Copy files
for split, indices_list in splits.items():
    img_dest_dir = dataset_dir / "images" / split
    lbl_dest_dir = dataset_dir / "labels" / split
    
    img_dest_dir.mkdir(parents=True, exist_ok=True)
    lbl_dest_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{split.upper()} ({len(indices_list)} images):")
    
    for idx in indices_list:
        img_file = all_images[idx]
        lbl_file = labels_source / (img_file.stem + ".txt")
        
        # Copy image
        img_dest = img_dest_dir / img_file.name
        shutil.copy2(img_file, img_dest)
        print(f"  ✓ {img_file.name}")
        
        # Copy label
        if lbl_file.exists():
            lbl_dest = lbl_dest_dir / lbl_file.name
            shutil.copy2(lbl_file, lbl_dest)
        else:
            print(f"    ⚠️  Warning: No label for {img_file.name}")

print("\n" + "="*60)
print("✅ Dataset organized successfully!")
print(f"  Train: {len(train_idx)}")
print(f"  Val:   {len(val_idx)}")
print(f"  Test:  {len(test_idx)}")
print("="*60)
