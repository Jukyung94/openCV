from pathlib import Path
import sys

def check_dataset_structure(dataset_dir):
    """Verify dataset is properly structured for YOLO training"""
    
    dataset_dir = Path(dataset_dir)
    
    print("="*60)
    print("Dataset Structure Verification")
    print("="*60)
    
    if not dataset_dir.exists():
        print(f"❌ Error: Dataset directory not found at {dataset_dir}")
        return False
    
    all_ok = True
    
    # Check train/val/test directories
    for split in ['train', 'val', 'test']:
        img_dir = dataset_dir / 'images' / split
        lbl_dir = dataset_dir / 'labels' / split
        
        print(f"\n{split.upper()}:")
        
        if not img_dir.exists():
            print(f"  ❌ Missing: {img_dir}")
            all_ok = False
        else:
            images = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
            print(f"  ✓ Images: {len(images)} files")
        
        if not lbl_dir.exists():
            print(f"  ❌ Missing: {lbl_dir}")
            all_ok = False
        else:
            labels = list(lbl_dir.glob('*.txt'))
            print(f"  ✓ Labels: {len(labels)} files")
            
            # Check for mismatches
            if img_dir.exists():
                images = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
                image_names = set(f.stem for f in images)
                label_names = set(f.stem for f in labels)
                
                missing_labels = image_names - label_names
                extra_labels = label_names - image_names
                
                if missing_labels:
                    print(f"  ⚠️  Missing labels for: {missing_labels}")
                    all_ok = False
                
                if extra_labels:
                    print(f"  ⚠️  Extra labels without images: {extra_labels}")
                    all_ok = False
                
                if not missing_labels and not extra_labels:
                    print(f"  ✓ Images and labels match")
    
    # Check data.yaml
    print(f"\nConfiguration:")
    data_yaml = Path(__file__).parent / 'data.yaml'
    if data_yaml.exists():
        print(f"  ✓ data.yaml found")
        with open(data_yaml, 'r') as f:
            content = f.read()
            print(f"    Content preview:")
            for line in content.split('\n')[:5]:
                if line.strip():
                    print(f"      {line}")
    else:
        print(f"  ❌ data.yaml not found at {data_yaml}")
        all_ok = False
    
    # Summary
    print("\n" + "="*60)
    if all_ok:
        print("✅ Dataset structure looks good! Ready for training.")
    else:
        print("⚠️  Please fix issues above before training.")
    print("="*60)
    
    return all_ok

if __name__ == "__main__":
    dataset_dir = Path(__file__).parent.parent / "dataset"
    check_dataset_structure(dataset_dir)
