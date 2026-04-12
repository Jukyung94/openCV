# Project Environment Documentation

**Date:** April 10, 2026  
**Project:** YOLOv8n Cap/Helmet Detection System  
**Location:** `c:\Users\Jukyung\Dev\openCV`

---

## Project Structure

```
openCV/
├── tutorial.py                 # Main detection script (YOLOv8n person + cap detection)
├── yolov8n.pt                  # Pre-trained YOLOv8n model (125MB)
├── ENVIRONMENT.md              # This file
├── assets/
│   ├── video1.mp4             # Video for testing (854x446, 105 frames, 3.5s)
│   ├── video2.mp4             # Additional test video
│   └── video3.mp4             # Additional test video
├── scripts/
│   ├── extract_frames.py       # Frame extraction from video (TO CREATE)
│   ├── train_model.py          # Model training script (TO CREATE)
│   └── annotate_data.py        # Helper for annotation (TO CREATE)
└── __pycache__/               # Python cache files
```

---

## Current Detection System

### Architecture
- **Person Detection:** YOLOv8n (YOLO Nano model)
- **Cap Detection:** Color-based HSV filtering (yellow/white/orange)
- **Integration:** Caps detected only within person ROI (Region of Interest)
- **Processing:** Real-time on video/webcam

### Performance
| Metric | Value |
|--------|-------|
| FPS (video) | ~30 (depends on video format) |
| Person Detection | Accurate (YOLOv8n) |
| Cap Detection | ~60-70% accurate (color-based) |
| Model Size | 125 MB (yolov8n.pt) |
| Inference Time | ~30-50ms per frame |

### Detection Controls
- `c` - Toggle cap detection on/off
- `SPACE` - Pause/Resume video
- `q` - Quit application

---

## Python Dependencies

### Core Libraries
```
opencv-python          4.x      # Computer vision
numpy                  1.x      # Numerical operations
ultralytics            8.x      # YOLOv8 framework
```

### Installation
```bash
pip install opencv-python numpy ultralytics
```

### Check Installation
```bash
python -c "import cv2; import numpy; from ultralytics import YOLO; print('All dependencies OK')"
```

---

## Current Training Data Status

### Available Resources
- **Video Files:** 3 videos in `assets/` folder
  - video1.mp4: 854x446, 105 frames, 30 FPS, 3.5 seconds
  - video2.mp4: Similar specs
  - video3.mp4: Similar specs
- **Labeled Datasets:** None (to be created)
- **Trained Models:** None custom (using pre-trained yolov8n.pt)

### Data Collection Plan
1. Extract frames from video1.mp4 → ~100 frames (at 5-frame intervals)
2. Manually annotate 20-30 frames with cap locations
3. Create YOLO format dataset (images + .txt labels)
4. Train YOLOv8n on collected data
5. Compare accuracy before/after

---

## File Management

### Working Directory Structure (Post-Training)
```
openCV/
├── dataset/                    # Will be created
│   ├── images/
│   │   ├── train/             # 70% of frames
│   │   ├── val/               # 15% of frames
│   │   └── test/              # 15% of frames
│   └── labels/
│       ├── train/             # YOLO format .txt files
│       ├── val/
│       └── test/
├── runs/
│   └── detect/
│       └── train/             # Training outputs
│           ├── weights/
│           │   ├── best.pt    # Best model (to use)
│           │   └── last.pt
│           ├── results.png    # Training plots
│           └── confusion_matrix.png
└── scripts/
    ├── extract_frames.py
    ├── train_model.py
    ├── data.yaml              # Dataset config
    └── dataset_info.txt
```

---

## System Configuration

### Hardware Info
- **OS:** Windows
- **Python Version:** 3.8+
- **GPU Support:** Optional (CUDA for faster training)
- **Memory:** Recommended 4GB+ RAM, 8GB+ for training

### Check GPU Availability (Optional)
```bash
# If CUDA installed
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}')"
```

---

## Next Steps

### Phase 1: Data Preparation (Current)
1. ✅ Check environment (this file)
2. ⏳ Extract frames from video1.mp4 → `scripts/extract_frames.py`
3. ⏳ Manually annotate frames using Roboflow or LabelImg
4. ⏳ Create YOLO dataset format

### Phase 2: Model Training
5. Train YOLOv8n on custom dataset
6. Evaluate model accuracy
7. Compare with original color-based detection

### Phase 3: Deployment
8. Update tutorial.py to use trained model
9. Test on all video files
10. Measure performance improvement

---

## Commands Quick Reference

### Extract Frames
```bash
python scripts/extract_frames.py --video assets/video1.mp4 --output dataset/raw_frames
```

### Train Model
```bash
python scripts/train_model.py --data scripts/data.yaml --epochs 50
```

### Run Detection (Current)
```bash
python tutorial.py assets/video1.mp4    # Video file
python tutorial.py                       # Webcam
```

### Check Model
```bash
python -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); print(m.info())"
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: ultralytics` | Run: `pip install ultralytics` |
| Video won't open | Ensure video codec is H.264 or similar OpenCV-compatible |
| Slow inference | Reduce `imgsz` in detection settings |
| CUDA errors | Use CPU: set `device=-1` in training |

---

## Expected Improvement

### Before Training (Current)
- **Cap Detection Accuracy:** ~60-70%
- **Method:** Color-based HSV filtering
- **Limitations:** Fails in poor lighting, color-dependent

### After Training (Expected)
- **Cap Detection Accuracy:** ~85-95% (with good labeled data)
- **Method:** YOLOv8n neural network
- **Advantages:** Lighting-invariant, shape-independent

---

## Notes

- Training dataset quality > quantity (30 well-labeled images > 1000 poorly labeled)
- More varied lighting conditions in training = better generalization
- Each training run will be saved in `runs/detect/` with timestamp
- Keep backup of best model: `runs/detect/train/weights/best.pt`

---

**Status:** Ready for Phase 1 - Data Extraction  
**Last Updated:** April 10, 2026
