"""
Comparison script: Color-based vs Trained Model Detection
Run both detection methods on video1 and show results side-by-side
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def detect_caps_color_based(frame, detected_persons):
    """Color-based detection (original method)"""
    # Import the function from tutorial
    import sys
    parent_dir = Path(__file__).parent.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))
    from tutorial import detect_yellow_cap_in_person_area
    return detect_yellow_cap_in_person_area(frame, detected_persons)

def detect_caps_trained_model(frame, trained_model):
    """Trained model detection"""
    try:
        results = trained_model(frame, conf=0.25, verbose=False)
        detected_caps = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                conf = float(box.conf[0])
                
                cx = x1 + w // 2
                cy = y1 + h // 2
                radius = max(w, h) // 2
                
                detected_caps.append({
                    'center': (cx, cy),
                    'radius': radius,
                    'bbox': (x1, y1, w, h),
                    'confidence': conf,
                    'area': w * h
                })
        return detected_caps
    except Exception as e:
        print(f"Trained model error: {e}")
        return []

def detect_persons(frame, yolo_model):
    """Detect persons using YOLOv8n"""
    results = yolo_model(frame, conf=0.5, verbose=False)
    detected_persons = []
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])
            if cls == 0:  # Person class
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                detected_persons.append({
                    'bbox': (x1, y1, w, h),
                    'center': (x1 + w//2, y1 + h//2)
                })
    return detected_persons

def draw_detected_caps(frame, caps, label="", color=(0, 255, 0)):
    """Draw detected caps on frame"""
    frame_copy = frame.copy()
    
    for cap in caps:
        cx, cy = cap['center']
        radius = cap['radius']
        
        # Draw cap circle
        cv2.circle(frame_copy, (cx, cy), radius, color, 2)
        cv2.circle(frame_copy, (cx, cy), 3, color, -1)
        
        # Draw label with confidence if available
        text = "Cap"
        if 'confidence' in cap:
            text = f"Cap ({cap['confidence']:.0%})"
        cv2.putText(frame_copy, text, (cx - radius, cy - radius - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Add header
    cv2.putText(frame_copy, f"{label}: {len(caps)} caps detected", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    return frame_copy

def main():
    video_path = Path("assets/video1.mp4")
    
    if not video_path.exists():
        print(f"Error: {video_path} not found")
        return
    
    # Load models
    print("Loading models...")
    yolo_model = YOLO('yolov8n.pt')
    
    trained_model_path = Path("runs/detect/runs/detect/cap_detection/weights/best.pt")
    if not trained_model_path.exists():
        print(f"Error: Trained model not found at {trained_model_path}")
        return
    
    trained_model = YOLO(str(trained_model_path))
    print("✓ Models loaded!")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    frame_num = 0
    paused = False
    
    print(f"\nVideo: {video_path.name}")
    print(f"Resolution: {width}x{height} @ {fps} FPS")
    print(f"Total frames: {frame_count}")
    print("\nControls:")
    print("  'q' - Quit | 'SPACE' - Pause/Resume | 'n' - Next frame | 'p' - Previous frame")
    print("\n" + "="*60)
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\nEnd of video reached.")
                break
            
            frame_num += 1
        
        # Detect persons
        persons = detect_persons(frame, yolo_model)
        
        # Detect caps with both methods
        caps_color = detect_caps_color_based(frame, persons)
        caps_trained = detect_caps_trained_model(frame, trained_model)
        
        # Draw caps on separate frames
        frame_color = draw_detected_caps(frame.copy(), caps_color, "COLOR-BASED", (0, 255, 0))
        frame_trained = draw_detected_caps(frame.copy(), caps_trained, "TRAINED MODEL", (255, 0, 0))
        
        # Add frame info
        frame_info = f"Frame: {frame_num}/{frame_count} ({frame_num/fps:.2f}s)"
        cv2.putText(frame_color, frame_info, (10, height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame_trained, frame_info, (10, height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Create side-by-side view
        combined = np.hstack([frame_color, frame_trained])
        
        # Show comparison
        cv2.imshow('Cap Detection Comparison: Color-Based vs Trained Model', combined)
        
        # Handle keyboard
        wait_time = 1 if not paused else 0
        key = cv2.waitKey(wait_time) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
            status = "PAUSED" if paused else "PLAYING"
            print(f"Video {status}")
        elif key == ord('n') and paused:
            # Next frame
            ret, frame = cap.read()
            if ret:
                frame_num += 1
        elif key == ord('p') and paused:
            # Previous frame (approximate by seeking)
            current_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, current_pos - 2))
            frame_num = max(1, frame_num - 1)
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n✅ Comparison complete!")

if __name__ == "__main__":
    main()
