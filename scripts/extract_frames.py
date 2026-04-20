import cv2
import os
from pathlib import Path

def extract_frames_from_video(video_path, output_dir, interval=15):
    """
    Extract frames from video at regular intervals
    
    Args:
        video_path: Path to the video file
        output_dir: Directory to save extracted frames
        interval: Extract every nth frame (default: 15)
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    frame_count = 0
    saved_count = 0
    
    print(f"Extracting frames from {video_path.name}...")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Save every nth frame
        if frame_count % interval == 0:
            filename = f"frame_{saved_count:06d}.jpg"
            filepath = output_dir / filename
            cv2.imwrite(str(filepath), frame)
            saved_count += 1
            print(f"  Saved {filename} (frame #{frame_count})")
        
        frame_count += 1
    
    cap.release()
    
    print(f"\nExtraction complete!")
    print(f"Total frames extracted: {saved_count}")
    print(f"Saved to: {output_dir}")
    
    return saved_count

if __name__ == "__main__":
    import sys
    
    # Extract from video1.mp4
    video_path = Path(__file__).parent.parent / "assets" / "video1.mp4"
    output_dir = Path(__file__).parent.parent / "dataset" / "raw_frames"
    
    if not video_path.exists():
        print(f"Error: Video not found at {video_path}")
        sys.exit(1)
    
    extract_frames_from_video(video_path, output_dir, interval=15)
    
    print("\n" + "="*50)
    print("Next step: Organize frames into train/val/test splits")
    print("Or upload frames to Roboflow for annotation")
    print("="*50)
