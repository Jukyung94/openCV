from ultralytics import YOLO
from pathlib import Path

# Model path
model_path = r"c:\Users\Jukyung\Dev\openCV\runs\cap_detection\weights\best.pt"

print(f"Testing trained model: {model_path}")
print("="*60)

if not Path(model_path).exists():
    print("Model not found! Training might still be running.")
    exit(1)

# Load model
model = YOLO(model_path)

# Get model info
print(f"\nModel classes: {model.names}")
print(f"Model loaded successfully!")

# Test on first video frame
video_path = Path(r"c:\Users\Jukyung\Dev\openCV\assets\video1.mp4")

print(f"\nTesting on {video_path.name}...")

import cv2
cap = cv2.VideoCapture(str(video_path))

if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"Frame shape: {frame.shape}")
        
        # Run inference
        results = model(frame, conf=0.25, verbose=False)
        
        detections = results[0].boxes.data
        print(f"Detections: {len(detections)} objects found")
        
        if len(detections) > 0:
            print("\nDetection details:")
            for i, detection in enumerate(detections):
                class_id = int(detection[5])
                confidence = float(detection[4])
                class_name = model.names[class_id]
                print(f"  {i+1}. {class_name}: {confidence:.2%}")
        else:
            print("No detections in frame")
    
    cap.release()
else:
    print("Could not open video")

print("\n" + "="*60)
print("✅ Model test complete!")
