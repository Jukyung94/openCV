import shutil
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

def organize_dataset(raw_frames_dir, images_dir, labels_dir, train_ratio=0.7, val_ratio=0.15):
    """
    Organize extracted frames and their labels into train/val/test splits
    
    Assumes:
    - raw_frames_dir contains extracted .jpg files
    - Corresponding .txt label files are in the same directory as images
    - Labels directory has the same structure with .txt files for each image
    
    Args:
        raw_frames_dir: Directory containing extracted frames
        images_dir: Base images directory (will create train/val/test subdirs)
        labels_dir: Base labels directory (will create train/val/test subdirs)
        train_ratio: Proportion for training (default: 0.7)
        val_ratio: Proportion for validation (default: 0.15)
    """
    
    raw_frames_dir = Path(raw_frames_dir)
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    
    # Get list of image files
    image_files = sorted([f for f in raw_frames_dir.glob('*.jpg')])
    print(f"Found {len(image_files)} image files")
    
    if len(image_files) == 0:
        print("No image files found. Run extract_frames.py first.")
        return
    
    # Create split directories
    for split in ['train', 'val', 'test']:
        (images_dir / split).mkdir(parents=True, exist_ok=True)
        (labels_dir / split).mkdir(parents=True, exist_ok=True)
    
    # Split indices
    test_ratio = 1 - train_ratio - val_ratio
    
    train_idx, temp_idx = train_test_split(
        range(len(image_files)),
        train_size=train_ratio,
        random_state=42
    )
    
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_ratio / (val_ratio + test_ratio),
        random_state=42
    )
    
    indices_split = {
        'train': train_idx,
        'val': val_idx,
        'test': test_idx
    }
    
    # Copy files to respective directories
    for split, indices in indices_split.items():
        for idx in indices:
            image_file = image_files[idx]
            label_file = raw_frames_dir / image_file.stem / '.txt'
            
            # Check if corresponding label exists
            # First check in the same raw_frames_dir
            label_path = raw_frames_dir / (image_file.stem + '.txt')
            if not label_path.exists():
                # Try different extensions/locations
                label_candidates = list(raw_frames_dir.glob(f"{image_file.stem}*"))
                label_candidates = [f for f in label_candidates if f.suffix == '.txt']
                if label_candidates:
                    label_path = label_candidates[0]
                else:
                    print(f"  Warning: No label found for {image_file.name}")
                    continue
            
            # Copy image
            dest_image = images_dir / split / image_file.name
            shutil.copy2(image_file, dest_image)
            
            # Copy label
            dest_label = labels_dir / split / label_path.name
            shutil.copy2(label_path, dest_label)
            
            print(f"  {split:5} - {image_file.name}")
    
    print("\n" + "="*60)
    print("Dataset organization complete!")
    print(f"Train: {len(indices_split['train'])} images")
    print(f"Val:   {len(indices_split['val'])} images")
    print(f"Test:  {len(indices_split['test'])} images")
    print("="*60)

if __name__ == "__main__":
    # Paths
    dataset_dir = Path(__file__).parent.parent / "dataset"
    raw_frames_dir = dataset_dir / "raw_frames"
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    
    print("Organizing dataset into train/val/test splits...")
    organize_dataset(raw_frames_dir, images_dir, labels_dir)
