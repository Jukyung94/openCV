import cv2
import numpy as np
import sys
from pathlib import Path
from collections import defaultdict

def detect_yellow_cap_color_based(frame):
    """
    Method 1: Color-based detection
    Detects yellow and white safety caps using HSV color range
    Best for: Quick detection of color-marked helmets
    """
    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define range for yellow color in HSV (expanded for better detection)
    # Yellow hue range is approximately 15-35 in OpenCV
    lower_yellow = np.array([10, 80, 80])  # Lower saturation threshold
    upper_yellow = np.array([40, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Define range for white color in HSV (light helmets, white hard hats)
    # More inclusive range for white detection
    lower_white1 = np.array([0, 0, 150])  # Lower value threshold for dimmer whites
    upper_white1 = np.array([180, 60, 255])  # Higher saturation tolerance
    mask_white1 = cv2.inRange(hsv, lower_white1, upper_white1)

    # Additional white range for very bright whites
    lower_white2 = np.array([0, 0, 200])
    upper_white2 = np.array([180, 20, 255])
    mask_white2 = cv2.inRange(hsv, lower_white2, upper_white2)

    # Combine white masks
    mask_white = cv2.bitwise_or(mask_white1, mask_white2)

    # Additional range for orange-yellow safety vests/caps
    lower_orange_yellow = np.array([5, 100, 100])
    upper_orange_yellow = np.array([15, 255, 255])
    mask_orange_yellow = cv2.inRange(hsv, lower_orange_yellow, upper_orange_yellow)

    # Combine all masks
    mask = cv2.bitwise_or(mask_yellow, mask_white)
    mask = cv2.bitwise_or(mask, mask_orange_yellow)

    # Apply morphological operations to reduce noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))  # Medium kernel for balance
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask

def detect_yellow_cap_contour(frame, mask):
    """
    Detects yellow cap shapes by finding contours in the color mask.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    detected_caps = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 300:  # Lower threshold for smaller caps
            continue

        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < 6:  # Lower radius threshold
            continue

        detected_caps.append({
            'center': (int(x), int(y)),
            'radius': int(radius),
            'area': area,
            'contour': contour
        })

    return detected_caps

def detect_yellow_cap_in_person_area(frame, persons, min_area=500):
    """
    Enhanced cap detection: Only detect caps within person bounding boxes
    This reduces false positives by focusing detection on relevant areas
    """
    detected_caps = []

    for person_idx, person in enumerate(persons):
        x, y, w, h = person['bbox']

        # Extract region of interest (ROI) around the person
        # Add some padding to capture caps that might extend slightly outside bbox
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)

        person_roi = frame[y1:y2, x1:x2]

        if person_roi.size == 0:
            continue

        # Apply color-based detection only on this ROI
        cap_mask = detect_yellow_cap_color_based(person_roi)
        caps_in_roi = detect_yellow_cap_contour(person_roi, cap_mask)

        # Filter caps to ensure they're in the upper portion of the person (head area)
        person_height = h
        head_region_top = y
        head_region_bottom = y + int(person_height * 0.4)  # Top 40% of person bbox

        # Adjust coordinates back to full frame coordinates and filter
        for cap in caps_in_roi:
            cx, cy = cap['center']
            radius = cap['radius']
            area = cap['area']

            # Adjust for ROI offset
            full_cx = cx + x1
            full_cy = cy + y1

            # Size validation: cap should be reasonably sized relative to person
            expected_min_radius = max(4, int(person_height * 0.015))  # At least 1.5% of person height, minimum 4px
            expected_max_radius = int(person_height * 0.12)  # At most 12% of person height

            # Only keep caps in the head region with reasonable size
            if (head_region_top <= full_cy <= head_region_bottom and
                expected_min_radius <= radius <= expected_max_radius):
                cap['center'] = (full_cx, full_cy)
                cap['person_idx'] = person_idx
                detected_caps.append(cap)

    return detected_caps


def iou(boxA, boxB):
    """Intersect over union for two bboxes (x, y, w, h)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    if interArea == 0:
        return 0.0

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    iou_val = interArea / float(boxAArea + boxBArea - interArea)

    return iou_val


def get_cap_bbox(cap):
    """Get bbox (x, y, w, h) from cap center/radius."""
    cx, cy = cap['center']
    r = cap['radius']
    x = max(0, cx - r)
    y = max(0, cy - r)
    w = r * 2
    h = r * 2
    return (x, y, w, h)


def assign_cap_to_person(caps, persons):
    """Assign each cap as on-person or off-person using IoU and position."""
    assigned = []
    for cap in caps:
        cap_box = get_cap_bbox(cap)
        cx, cy = cap['center']
        cap_status = 'off_person'
        matched_person_idx = None

        # check if cap center is inside person bbox and near top region
        for idx, person in enumerate(persons):
            x, y, w, h = person['bbox']
            head_region_height = y + int(h * 0.35)
            is_center_in_person = (x <= cx <= x + w and y <= cy <= y + h)
            if is_center_in_person and cy <= head_region_height:
                cap_status = 'on_person'
                matched_person_idx = idx
                break

            # also use IoU fallback for robustness
            if iou(cap_box, person['bbox']) > 0.2:
                cap_status = 'on_person'
                matched_person_idx = idx
                break

        assigned.append({
            'cap': cap,
            'bbox': cap_box,
            'status': cap_status,
            'person_idx': matched_person_idx
        })

    return assigned


def detect_persons_yolov8(frame, model):
    """
    Method 3: YOLOv8 Deep Learning Detection
    State-of-the-art person detection using neural networks
    Best for: Most accurate person detection
    Requires: pip install ultralytics
    """
    try:
        results = model(frame, conf=0.5, verbose=False)
        
        detected_persons = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                # Class 0 = person in COCO dataset
                if cls == 0:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    conf = float(box.conf[0])
                    
                    detected_persons.append({
                        'bbox': (x1, y1, w, h),
                        'center': (x1 + w//2, y1 + h//2),
                        'confidence': conf
                    })
        
        return detected_persons
    except Exception as e:
        print(f"YOLOv8 error: {e}")
        return []

def detect_caps_trained_model(frame, trained_model):
    """
    Method 2: Trained YOLOv8n Model
    Deep learning model trained on your custom dataset (14 images)
    Best for: High accuracy helmet/cap detection
    Model trained to detect: helmets/caps class
    """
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
                cls = int(box.cls[0])
                
                # Convert to cap format consistent with color-based detection
                cx = x1 + w // 2
                cy = y1 + h // 2
                radius = max(w, h) // 2
                
                detected_caps.append({
                    'center': (cx, cy),
                    'radius': radius,
                    'bbox': (x1, y1, w, h),
                    'confidence': conf,
                    'class_id': cls,
                    'area': w * h
                })
        
        return detected_caps
    except Exception as e:
        print(f"Trained model error: {e}")
        return []

def draw_person_detections(frame, detected_persons, method_name="Detection"):
    """Draw detected persons on the frame with bounding boxes and tracking"""
    frame_copy = frame.copy()
    
    for i, person in enumerate(detected_persons):
        bbox = person['bbox']
        center = person['center']
        
        x, y, w, h = bbox
        
        # Draw bounding box
        cv2.rectangle(frame_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw center point
        cv2.circle(frame_copy, center, 5, (0, 0, 255), -1)
        
        # Draw label
        label = f"Person {i+1}"
        if 'confidence' in person and person['confidence'] > 0:
            label += f" ({person['confidence']:.2f})"
        
        cv2.putText(frame_copy, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Display method name and count
    cv2.putText(frame_copy, f"{method_name}: {len(detected_persons)} persons detected", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return frame_copy

def main(video_source=None):
    """
    Main function for detection (cap or person)
    
    Args:
        video_source: None for webcam, or path to video file
    """
    # Open video source (webcam or file)
    if video_source is None:
        cap = cv2.VideoCapture(0)
        source_name = "Webcam"
        print("Opening webcam...")
    else:
        if not Path(video_source).exists():
            print(f"Error: Video file '{video_source}' not found.")
            return
        cap = cv2.VideoCapture(video_source)
        source_name = Path(video_source).name
        print(f"Opening video file: {source_name}")

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\nVideo Information:")
    print(f"  Source: {source_name}")
    print(f"  Resolution: {width}x{height}")
    if frame_count > 0:
        print(f"  Total frames: {frame_count}")
        print(f"  Duration: {frame_count/fps:.2f} seconds")
    print(f"  FPS: {fps}")

    # Detection configuration
    cap_detection_enabled = True
    cap_detection_method = "color"  # "color" or "trained"
    frame_num = 0
    paused = False
    display_frame = None
    
    # Load YOLOv8 model (person detection)
    try:
        from ultralytics import YOLO
        print("\nLoading YOLOv8n model (person detection)...")
        yolo_model = YOLO('yolov8n.pt')
        print("✓ YOLOv8n loaded successfully!")
    except ImportError:
        print("\nError: YOLOv8 not installed. Install with: pip install ultralytics")
        return
    except Exception as e:
        print(f"\nError loading YOLOv8 model: {e}")
        return
    
    # Load trained model (cap detection)
    trained_model = None
    try:
        from ultralytics import YOLO
        trained_model_path = Path("runs/cap_detection/weights/best.pt")
        if trained_model_path.exists():
            print("Loading trained model (cap detection)...")
            trained_model = YOLO(str(trained_model_path))
            print("✓ Trained model loaded successfully!")
        else:
            print(f"⚠ Warning: Trained model not found at {trained_model_path}")
            print("  Will use color-based detection only")
    except Exception as e:
        print(f"⚠ Warning: Could not load trained model: {e}")
        print("  Will use color-based detection only")
    
    print("\n" + "="*60)
    print("CONTROLS:")
    print("  Press 'c' - Toggle cap detection: OFF/ON")
    print("  Press 'm' - Toggle detection method: color / trained model")
    print("  Press 'SPACE' - Pause/Resume")
    print("  Press 'q' - Quit")
    print(f"\n  Person Detection: YOLOv8n")
    print(f"  Cap Detection Method: {cap_detection_method.upper()}")
    print(f"  Trained Model Available: {'YES' if trained_model else 'NO'}")
    print("="*60 + "\n")
    
    while True:
        if not paused:
            # Capture frame-by-frame
            ret, frame = cap.read()

            if not ret:
                print("\nEnd of video reached.")
                break
            
            frame_num += 1

            # Detect persons using YOLOv8
            detected_persons = detect_persons_yolov8(frame, yolo_model)
            method_name = "YOLOv8n Person Detection"

            # Detect caps based on selected method
            if cap_detection_enabled:
                if cap_detection_method == "trained" and trained_model:
                    # Use trained model detection
                    detected_caps = detect_caps_trained_model(frame, trained_model)
                else:
                    # Use color-based detection (original method)
                    detected_caps = detect_yellow_cap_in_person_area(frame, detected_persons)
            else:
                detected_caps = []

            # Associate caps with persons (simplified since caps are already in person areas)
            caps_with_status = []
            for detected_cap in detected_caps:
                person_idx = detected_cap.get('person_idx', None)
                caps_with_status.append({
                    'cap': detected_cap,
                    'bbox': get_cap_bbox(detected_cap),
                    'status': 'on_person',  # All detected caps are within person areas
                    'person_idx': person_idx
                })

            # Draw people and caps onto the frame
            display_frame = draw_person_detections(frame, detected_persons, method_name)

            # Add status line showing current detection settings
            cap_status = "ON" if cap_detection_enabled else "OFF"
            method_short = "YOLOv8n"
            cap_method_name = cap_detection_method.upper()
            if cap_detection_method == "trained":
                cap_method_name = "TRAINED"
            elif cap_detection_method == "color":
                cap_method_name = "COLOR"
            status_text = f"Person: {method_short} | Caps: {cap_status} | Method: {cap_method_name} | Persons: {len(detected_persons)}"
            cv2.putText(display_frame, status_text, (10, height - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_frame, status_text, (10, height - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)  # Black outline

            caps_on = 0
            caps_off = 0
            for c in caps_with_status:
                cap_obj = c['cap']
                x, y, w, h = c['bbox']
                status = c['status']
                color = (0, 255, 0) if status == 'on_person' else (0, 0, 255)

                if status == 'on_person':
                    caps_on += 1
                else:
                    caps_off += 1

                # Draw cap bounding circle and overlay
                cx, cy = cap_obj['center']
                radius = cap_obj['radius']
                cv2.circle(display_frame, (cx, cy), radius, color, 2)
                cv2.circle(display_frame, (cx, cy), 3, color, -1)
                
                # Get confidence if available (from trained model)
                conf_text = ""
                if 'confidence' in cap_obj and cap_obj['confidence'] > 0:
                    conf_text = f" ({cap_obj['confidence']:.0%})"
                cv2.putText(display_frame, f"Cap {status}{conf_text}", (cx - radius, cy - radius - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Update status line with cap counts if enabled
            if cap_detection_enabled:
                status_text = f"YOLOv8n | Caps: {cap_status} | Method: {cap_method_name} | Persons: {len(detected_persons)} | Caps: {caps_on}"
                cv2.putText(display_frame, status_text, (10, height - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)  # Black outline

            if cap_detection_enabled:
                cap_method_display = "TRAINED" if cap_detection_method == "trained" else "COLOR"
                cv2.putText(display_frame, f"Detection: {cap_method_display} | Total caps: {len(caps_with_status)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "Cap detection: OFF", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Add frame info for videos
            if frame_count > 0:
                time_str = f"{frame_num/fps:.2f}s" if fps > 0 else "N/A"
                cv2.putText(display_frame, f"Frame: {frame_num}/{frame_count} ({time_str})", 
                           (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Show detection window
        if display_frame is not None:
            cv2.imshow('YOLOv8n Person & Cap Detection', display_frame)

        # Handle keyboard input
        wait_time = 1 if not paused else 0
        key = cv2.waitKey(wait_time) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c'):
            cap_detection_enabled = not cap_detection_enabled
            status = "ENABLED" if cap_detection_enabled else "DISABLED"
            print(f"\n→ Cap detection {status}")
        elif key == ord('m'):
            if trained_model:
                cap_detection_method = "trained" if cap_detection_method == "color" else "color"
                method_name = "TRAINED MODEL" if cap_detection_method == "trained" else "COLOR-BASED"
                print(f"\n→ Switched to: {method_name} detection")
            else:
                print("\n⚠ Trained model not available. Using color-based detection only.")
        elif key == ord(' '):
            paused = not paused
            status = "PAUSED" if paused else "PLAYING"
            print(f"Video {status}")

    # Release the capture and close windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Video file provided as command-line argument
        video_file = sys.argv[1]
        main(video_file)
    else:
        # No argument - use webcam
        main()