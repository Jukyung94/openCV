"""
Enhanced Helmet Detection with Compliance Checking
Real-time detection of people and helmets with compliance status visualization.

Controls:
  'm' - Toggle detection method (color-based vs trained model)
  'c' - Toggle detection on/off
  'h' - Show/hide compliance statistics
  'SPACE' - Pause/resume
  'q' - Quit
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import sys

# Import compliance detector
sys.path.insert(0, str(Path(__file__).parent))
from helmet_compliance import HelmetComplianceDetector


class EnhancedDetectionApp:
    """Enhanced detection app with compliance checking."""
    
    def __init__(self, helmet_model_path=None):
        """Initialize the detection app."""
        print("[INFO] Loading models...")
        
        # Load compliance detector (includes person & helmet detection)
        self.compliance_detector = HelmetComplianceDetector(helmet_model_path)
        self.yolo_person = self.compliance_detector.person_model
        
        # Detection settings
        self.detection_enabled = True
        self.show_stats = True
        self.paused = False
        self.frame_count = 0
        self.fps_clock = cv2.getTickCount()
        
        print("[INFO] Models loaded successfully!")
    
    def detect_yellow_cap_color_based(self, frame_hsv, person_boxes, min_area=50):
        """
        Color-based helmet detection (HSV filtering).
        
        Args:
            frame_hsv: HSV image
            person_boxes: List of person bounding boxes
            min_area: Minimum contour area
            
        Returns:
            List of helmet bounding boxes [x1, y1, x2, y2]
        """
        # Define HSV range for yellow/orange caps
        lower_yellow = np.array([15, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        
        mask = cv2.inRange(frame_hsv, lower_yellow, upper_yellow)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        helmets = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, w, h = cv2.boundingRect(contour)
                helmets.append([x, y, x + w, y + h])
        
        return helmets
    
    def process_frame(self, frame, use_compliance=True):
        """
        Process a single frame with enhanced detection.
        
        Args:
            frame: Input frame
            use_compliance: Use compliance detection (recommended)
            
        Returns:
            Processed frame with annotations
        """
        if not self.detection_enabled:
            return frame
        
        if use_compliance:
            # Use compliance detector (better approach)
            result = self.compliance_detector.detect_compliance(frame)
            output = self.compliance_detector.visualize_compliance(frame, result, self.show_stats)
            
            # Store result for potential logging
            self.last_result = result
            return output
        else:
            # Fallback to separate detection
            return frame
    
    def run_video(self, video_path, display_fps=True):
        """
        Run detection on video file.
        
        Args:
            video_path: Path to video file
            display_fps: Show FPS counter
        """
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path}")
            return
        
        print(f"[INFO] Playing: {video_path}")
        print("[INFO] Controls: m=method, c=toggle, h=stats, SPACE=pause, q=quit")
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        window_name = "Helmet Compliance Detection"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        frame_delay = int(1000 / fps) if fps > 0 else 30
        
        while True:
            if not self.paused:
                ret, frame = cap.read()
                if not ret:
                    print("[INFO] End of video")
                    break
                
                self.frame_count += 1
                
                # Process frame
                output = self.process_frame(frame)
                
                # Add FPS counter
                if display_fps:
                    elapsed = (cv2.getTickCount() - self.fps_clock) / cv2.getTickFrequency()
                    current_fps = 1 / elapsed if elapsed > 0 else 0
                    cv2.putText(output, f"FPS: {current_fps:.1f}", (10, frame_height - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    self.fps_clock = cv2.getTickCount()
                
                # Add frame counter
                cv2.putText(output, f"Frame: {self.frame_count}", (frame_width - 150, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Display frame
            cv2.imshow(window_name, output)
            
            # Handle keyboard input
            key = cv2.waitKey(frame_delay) & 0xFF
            
            if key == ord('q'):
                print("[INFO] Exiting...")
                break
            elif key == ord('c'):
                self.detection_enabled = not self.detection_enabled
                status = "ON" if self.detection_enabled else "OFF"
                print(f"[INFO] Detection: {status}")
            elif key == ord('h'):
                self.show_stats = not self.show_stats
                status = "ON" if self.show_stats else "OFF"
                print(f"[INFO] Statistics: {status}")
            elif key == ord(' '):
                self.paused = not self.paused
                status = "PAUSED" if self.paused else "PLAYING"
                print(f"[INFO] {status}")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def run_webcam(self, display_fps=True):
        """Run detection on webcam stream."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam")
            return
        
        print("[INFO] Webcam started")
        print("[INFO] Controls: m=method, c=toggle, h=stats, SPACE=pause, q=quit")
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        window_name = "Helmet Compliance Detection - Webcam"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        while True:
            if not self.paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.frame_count += 1
                
                # Process frame
                output = self.process_frame(frame)
                
                # Add FPS counter
                if display_fps:
                    elapsed = (cv2.getTickCount() - self.fps_clock) / cv2.getTickFrequency()
                    current_fps = 1 / elapsed if elapsed > 0 else 0
                    cv2.putText(output, f"FPS: {current_fps:.1f}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    self.fps_clock = cv2.getTickCount()
            
            cv2.imshow(window_name, output)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.detection_enabled = not self.detection_enabled
            elif key == ord('h'):
                self.show_stats = not self.show_stats
            elif key == ord(' '):
                self.paused = not self.paused
        
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Helmet Compliance Detection")
    parser.add_argument("--video", type=str, default="assets/video1.mp4", 
                       help="Path to video file")
    parser.add_argument("--webcam", action="store_true", 
                       help="Use webcam instead of video file")
    parser.add_argument("--model", type=str, default=None,
                       help="Path to trained helmet model")
    
    args = parser.parse_args()
    
    # Initialize app
    app = EnhancedDetectionApp(args.model)
    
    # Run detection
    if args.webcam:
        app.run_webcam()
    else:
        if Path(args.video).exists():
            app.run_video(args.video)
        else:
            print(f"[ERROR] Video not found: {args.video}")
