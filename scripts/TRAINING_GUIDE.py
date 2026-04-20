"""
YOLOv8 Training Setup Guide

This script provides step-by-step instructions for training YOLOv8 with video1.mp4

Workflow:
1. Extract frames from video1.mp4 using extract_frames.py
2. Upload frames to Roboflow for annotation (or use existing labels)
3. Download labeled dataset from Roboflow
4. Organize dataset into train/val/test splits using organize_dataset.py
5. Train model using train_model.py

Step-by-step commands:
"""

import subprocess
import sys
from pathlib import Path

def print_step(number, title, command=None, description=None):
    print(f"\n{'='*60}")
    print(f"STEP {number}: {title}")
    print('='*60)
    if description:
        print(description)
    if command:
        print(f"\nCommand:\n  {command}")

def main():
    script_dir = Path(__file__).parent
    
    print("\n" + "="*60)
    print("YOLOv8 TRAINING WORKFLOW - VIDEO1")
    print("="*60)
    
    print_step(
        1, 
        "Extract Frames from video1.mp4",
        "python scripts/extract_frames.py",
        "Extracts frames from video1.mp4 and saves to dataset/raw_frames/\n"
        "This will create ~40-50 frames depending on video length."
    )
    
    print_step(
        2,
        "Prepare Roboflow Labels",
        "Manual step in Roboflow",
        "Upload the extracted frames to Roboflow for annotation.\n"
        "Or use your existing Roboflow dataset (14 images with labels)."
    )
    
    print_step(
        3,
        "Download from Roboflow",
        "Manual step",
        "Download the dataset from Roboflow in YOLO format.\n"
        "This gives you images/ and labels/ directories with train/val/test splits.\n"
        "Extract to: dataset/images/ and dataset/labels/"
    )
    
    print_step(
        4,
        "Verify Dataset Structure",
        "python setup/check_dataset.py",
        "Verifies that images and labels are properly organized."
    )
    
    print_step(
        5,
        "Train YOLOv8 Model",
        "python scripts/train_model.py --epochs 50 --batch 8",
        "Trains the model using data.yaml configuration.\n"
        "Options:\n"
        "  --epochs N    : Number of training epochs (default: 50)\n"
        "  --batch N     : Batch size (default: 8)\n"
        "  --device N    : GPU device 0 or 'cpu' (default: 0)\n"
        "  --patience N  : Early stopping epochs (default: 20)"
    )
    
    print_step(
        6,
        "Check Training Results",
        "",
        "After training, check results in:\n"
        "  runs/detect/cap_detection/\n"
        "  Best model: runs/detect/cap_detection/weights/best.pt\n"
        "  Metrics: runs/detect/cap_detection/results.csv"
    )
    
    print("\n" + "="*60)
    print("QUICK START (with existing Roboflow data)")
    print("="*60)
    print("""
If you already have the dataset organized:

1. Ensure your directory structure is:
   dataset/
   ├── images/
   │   ├── train/ (10 images)
   │   ├── val/   (2 images)
   │   └── test/  (2 images)
   └── labels/
       ├── train/ (10 .txt files)
       ├── val/   (2 .txt files)
       └── test/  (2 .txt files)

2. Run training:
   python scripts/train_model.py --epochs 50 --batch 8

3. Monitor training progress in the terminal output
""")
    
    print("\n" + "="*60)
    print("TROUBLESHOOTING")
    print("="*60)
    print("""
Problem: "ModuleNotFoundError: No module named 'ultralytics'"
Solution: pip install ultralytics

Problem: "CUDA device not found"
Solution: Use --device cpu to train on CPU instead

Problem: "Data labels mismatch"
Solution: Ensure each image has a corresponding .txt file with same name

Problem: "Only X images in training directory"
Solution: Check that your Roboflow dataset was extracted correctly
""")

if __name__ == "__main__":
    main()
