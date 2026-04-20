"""
Helmet Compliance Detection Module
Determines if detected people are wearing helmets and generates compliance reports.
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


class HelmetComplianceDetector:
    """Detects people and helmets, then determines compliance."""
    
    def __init__(self, helmet_model_path=None, person_conf=0.5, helmet_conf=0.25):
        """
        Initialize the compliance detector.
        
        Args:
            helmet_model_path: Path to trained helmet model
            person_conf: Confidence threshold for person detection
            helmet_conf: Confidence threshold for helmet detection
        """
        # Load base YOLO model for person detection
        self.person_model = YOLO("yolov8n.pt")
        
        # Load trained helmet model
        if helmet_model_path is None:
            helmet_model_path = Path("runs/cap_detection/weights/best.pt")
        self.helmet_model = YOLO(str(helmet_model_path))
        
        self.person_conf = person_conf
        self.helmet_conf = helmet_conf
        self.person_class_id = 0  # COCO class 0 = person
    
    def calculate_iou(self, box1, box2):
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            box1: [x1, y1, x2, y2] format
            box2: [x1, y1, x2, y2] format
            
        Returns:
            IoU score (0-1)
        """
        # Calculate intersection area
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        if x2_inter < x1_inter or y2_inter < y1_inter:
            return 0.0
        
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # Calculate union area
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def is_helmet_on_person(self, person_box, helmet_box, iou_threshold=0.1):
        """
        Determine if helmet is worn by person based on spatial logic.
        
        Strategy:
        1. Helmet should be above person's shoulders (top 20% of person bbox)
        2. Helmet should be horizontally aligned with person
        3. Some overlap expected (IoU > threshold)
        
        Args:
            person_box: Person bounding box [x1, y1, x2, y2]
            helmet_box: Helmet bounding box [x1, y1, x2, y2]
            iou_threshold: Minimum IoU to consider as match
            
        Returns:
            bool: True if helmet appears to be worn by person
        """
        person_x1, person_y1, person_x2, person_y2 = person_box
        helmet_x1, helmet_y1, helmet_x2, helmet_y2 = helmet_box
        
        person_width = person_x2 - person_x1
        person_height = person_y2 - person_y1
        
        # Head region: top 25% of person (approximately where head should be)
        head_y_max = person_y1 + person_height * 0.3
        
        # Helmet center should be near head region
        helmet_center_y = (helmet_y1 + helmet_y2) / 2
        helmet_center_x = (helmet_x1 + helmet_x2) / 2
        
        # Check 1: Helmet should be in upper region (not below shoulders)
        if helmet_center_y > head_y_max + person_height * 0.2:
            return False
        
        # Check 2: Horizontal alignment (helmet should be above person center ±40%)
        person_center_x = (person_x1 + person_x2) / 2
        horizontal_tolerance = person_width * 0.5
        
        if abs(helmet_center_x - person_center_x) > horizontal_tolerance:
            return False
        
        # Check 3: Some spatial overlap/proximity
        iou = self.calculate_iou(person_box, helmet_box)
        
        # Allow matching if IoU > threshold OR helmet vertically above person
        if helmet_center_y < person_y1:  # Helmet above person bbox
            return True
        
        return iou > iou_threshold
    
    def detect_compliance(self, frame):
        """
        Detect people and helmets, determine compliance status.
        
        Returns:
            {
                'people': [{'box': [x1, y1, x2, y2], 'conf': float, 'wearing_helmet': bool, 'helmet_box': [...]}],
                'helmets': [{'box': [x1, y1, x2, y2], 'conf': float, 'person_id': int or None}],
                'compliance_rate': float (0-1),
                'total_people': int,
                'protected_people': int,
            }
        """
        # Detect people
        person_results = self.person_model(frame, conf=self.person_conf, verbose=False)
        people = []
        
        for detection in person_results[0].boxes:
            if int(detection.cls) == self.person_class_id:
                box = detection.xyxy[0].cpu().numpy()
                conf = detection.conf.item()
                people.append({
                    'box': box,
                    'conf': conf,
                    'wearing_helmet': False,
                    'helmet_box': None,
                    'helmet_conf': None
                })
        
        # Detect helmets
        helmet_results = self.helmet_model(frame, conf=self.helmet_conf, verbose=False)
        helmets = []
        matched_helmets = set()
        
        for detection in helmet_results[0].boxes:
            helmet_box = detection.xyxy[0].cpu().numpy()
            helmet_conf = detection.conf.item()
            helmets.append({
                'box': helmet_box,
                'conf': helmet_conf,
                'person_id': None
            })
        
        # Match helmets to people
        for person_idx, person in enumerate(people):
            best_helmet_idx = -1
            best_score = -1
            
            for helmet_idx, helmet in enumerate(helmets):
                if helmet_idx in matched_helmets:
                    continue
                
                # Check if helmet matches this person
                if self.is_helmet_on_person(person['box'], helmet['box']):
                    # Prefer helmet with higher confidence
                    if helmet['conf'] > best_score:
                        best_score = helmet['conf']
                        best_helmet_idx = helmet_idx
            
            # Assign helmet to person
            if best_helmet_idx != -1:
                person['wearing_helmet'] = True
                person['helmet_box'] = helmets[best_helmet_idx]['box']
                person['helmet_conf'] = helmets[best_helmet_idx]['conf']
                helmets[best_helmet_idx]['person_id'] = person_idx
                matched_helmets.add(best_helmet_idx)
        
        # Calculate compliance rate
        total_people = len(people)
        protected_people = sum(1 for p in people if p['wearing_helmet'])
        compliance_rate = protected_people / total_people if total_people > 0 else 0.0
        
        return {
            'people': people,
            'helmets': helmets,
            'compliance_rate': compliance_rate,
            'total_people': total_people,
            'protected_people': protected_people,
        }
    
    def visualize_compliance(self, frame, detection_result, show_stats=True):
        """
        Visualize detection results with compliance status.
        
        Args:
            frame: Input image/frame
            detection_result: Result from detect_compliance()
            show_stats: Whether to show compliance statistics
            
        Returns:
            Annotated frame with bounding boxes and compliance status
        """
        output = frame.copy()
        
        # Draw people
        for person in detection_result['people']:
            x1, y1, x2, y2 = map(int, person['box'])
            
            # Color: green = wearing helmet, red = no helmet
            if person['wearing_helmet']:
                color = (0, 255, 0)  # Green
                status = "PROTECTED"
            else:
                color = (0, 0, 255)  # Red
                status = "NO HELMET"
            
            # Draw person bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Draw status label
            label = f"Person: {status}"
            cv2.putText(output, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw helmet box if wearing helmet
            if person['wearing_helmet'] and person['helmet_box'] is not None:
                hx1, hy1, hx2, hy2 = map(int, person['helmet_box'])
                cv2.rectangle(output, (hx1, hy1), (hx2, hy2), (0, 255, 0), 2)
                helmet_conf = person['helmet_conf']
                cv2.putText(output, f"Helmet: {helmet_conf:.2f}", (hx1, hy1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Draw unmatched helmets (not on any person)
        for helmet in detection_result['helmets']:
            if helmet['person_id'] is None:  # Not matched to a person
                x1, y1, x2, y2 = map(int, helmet['box'])
                cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 255), 2)  # Yellow
                cv2.putText(output, "Helmet (unmatched)", (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Draw statistics
        if show_stats:
            stats_text = [
                f"Total People: {detection_result['total_people']}",
                f"Protected: {detection_result['protected_people']}",
                f"Compliance: {detection_result['compliance_rate']:.1%}"
            ]
            
            y_offset = 30
            for stat in stats_text:
                cv2.putText(output, stat, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 30
        
        return output


if __name__ == "__main__":
    # Example usage
    detector = HelmetComplianceDetector()
    
    # Test on a video frame
    video_path = "assets/video1.mp4"
    cap = cv2.VideoCapture(video_path)
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            # Detect compliance
            result = detector.detect_compliance(frame)
            
            # Print results
            print(f"Total People: {result['total_people']}")
            print(f"Protected: {result['protected_people']}")
            print(f"Compliance Rate: {result['compliance_rate']:.1%}")
            print("\nDetailed Results:")
            for i, person in enumerate(result['people']):
                status = "✓ Wearing Helmet" if person['wearing_helmet'] else "✗ No Helmet"
                print(f"  Person {i}: {status} (conf: {person['conf']:.2f})")
            
            # Visualize
            annotated = detector.visualize_compliance(frame, result)
            cv2.imwrite("compliance_test.jpg", annotated)
            print("\nVisualization saved to: compliance_test.jpg")
        
        cap.release()
