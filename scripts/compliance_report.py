"""
Helmet Compliance Report Generator
Analyzes entire video and generates compliance statistics report.
"""

import cv2
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent))
from helmet_compliance import HelmetComplianceDetector


class ComplianceReportGenerator:
    """Generate detailed compliance reports from video analysis."""
    
    def __init__(self, helmet_model_path=None):
        """Initialize report generator."""
        self.detector = HelmetComplianceDetector(helmet_model_path)
        self.report_data = {
            'timestamp': datetime.now().isoformat(),
            'total_frames': 0,
            'frames_analyzed': 0,
            'person_detections': [],
            'compliance_by_frame': [],
            'aggregate_stats': {},
        }
    
    def analyze_video(self, video_path, sample_rate=1, verbose=True):
        """
        Analyze entire video for compliance.
        
        Args:
            video_path: Path to video file
            sample_rate: Process every Nth frame (1=all, 5=every 5th)
            verbose: Print progress to console
            
        Returns:
            Report data dictionary
        """
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path}")
            return None
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Analyzing: {Path(video_path).name}")
            print(f"{'='*60}")
            print(f"Total Frames: {total_frames}")
            print(f"FPS: {fps:.2f}")
            print(f"Resolution: {width}x{height}")
            print(f"Sample Rate: Every {sample_rate} frame(s)")
            print(f"{'='*60}\n")
        
        self.report_data['total_frames'] = total_frames
        self.report_data['video_file'] = str(video_path)
        self.report_data['fps'] = fps
        self.report_data['resolution'] = [width, height]
        
        # Statistics tracking
        compliance_scores = []
        people_counts = []
        protected_counts = []
        frames_with_people = 0
        
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every Nth frame
            if frame_idx % sample_rate == 0:
                # Detect compliance
                result = self.detector.detect_compliance(frame)
                
                # Record frame data
                frame_data = {
                    'frame_number': frame_idx,
                    'timestamp_sec': frame_idx / fps if fps > 0 else 0,
                    'total_people': result['total_people'],
                    'protected_people': result['protected_people'],
                    'compliance_rate': result['compliance_rate'],
                    'people_details': [
                        {
                            'person_id': i,
                            'wearing_helmet': p['wearing_helmet'],
                            'confidence': float(p['conf']),
                            'helmet_confidence': float(p['helmet_conf']) if p['helmet_conf'] else None,
                        }
                        for i, p in enumerate(result['people'])
                    ]
                }
                
                self.report_data['compliance_by_frame'].append(frame_data)
                
                # Update statistics
                compliance_scores.append(result['compliance_rate'])
                people_counts.append(result['total_people'])
                protected_counts.append(result['protected_people'])
                
                if result['total_people'] > 0:
                    frames_with_people += 1
                
                # Progress indicator
                if verbose and frame_idx % (sample_rate * 30) == 0:
                    progress = (frame_idx / total_frames) * 100
                    print(f"Progress: {progress:.1f}% | Frame {frame_idx}/{total_frames} | "
                          f"Compliance: {result['compliance_rate']:.1%}")
            
            frame_idx += 1
        
        cap.release()
        
        # Calculate aggregate statistics
        self.report_data['frames_analyzed'] = len(self.report_data['compliance_by_frame'])
        
        if compliance_scores:
            self.report_data['aggregate_stats'] = {
                'average_compliance_rate': float(np.mean(compliance_scores)),
                'min_compliance_rate': float(np.min(compliance_scores)),
                'max_compliance_rate': float(np.max(compliance_scores)),
                'std_compliance_rate': float(np.std(compliance_scores)),
                'average_people_per_frame': float(np.mean(people_counts)) if people_counts else 0,
                'total_person_detections': int(np.sum(people_counts)),
                'frames_with_people': frames_with_people,
                'total_protected_detections': int(np.sum(protected_counts)),
                'overall_protection_rate': float(np.sum(protected_counts) / np.sum(people_counts)) 
                                           if np.sum(people_counts) > 0 else 0,
            }
        
        if verbose:
            self._print_summary()
        
        return self.report_data
    
    def _print_summary(self):
        """Print summary statistics."""
        stats = self.report_data['aggregate_stats']
        
        print(f"\n{'='*60}")
        print("COMPLIANCE ANALYSIS SUMMARY")
        print(f"{'='*60}")
        print(f"Frames Analyzed: {self.report_data['frames_analyzed']}")
        print(f"Frames with People: {stats.get('frames_with_people', 0)}")
        print(f"\n📊 COMPLIANCE METRICS:")
        print(f"  Average Compliance:  {stats.get('average_compliance_rate', 0):.1%}")
        print(f"  Min Compliance:      {stats.get('min_compliance_rate', 0):.1%}")
        print(f"  Max Compliance:      {stats.get('max_compliance_rate', 0):.1%}")
        print(f"  Std Deviation:       {stats.get('std_compliance_rate', 0):.3f}")
        print(f"\n👥 DETECTION METRICS:")
        print(f"  Total People Detected:    {stats.get('total_person_detections', 0)}")
        print(f"  Avg People per Frame:     {stats.get('average_people_per_frame', 0):.1f}")
        print(f"  Total Protected:          {stats.get('total_protected_detections', 0)}")
        print(f"  Overall Protection Rate:  {stats.get('overall_protection_rate', 0):.1%}")
        print(f"{'='*60}\n")
    
    def save_report_json(self, output_path="compliance_report.json"):
        """Save report as JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.report_data, f, indent=2)
        print(f"[INFO] JSON report saved: {output_path}")
    
    def save_report_markdown(self, output_path="compliance_report.md"):
        """Save report as Markdown file."""
        stats = self.report_data['aggregate_stats']
        
        md_content = f"""# Helmet Compliance Report

**Generated**: {self.report_data['timestamp']}

## Video Information

- **File**: {self.report_data.get('video_file', 'N/A')}
- **Total Frames**: {self.report_data['total_frames']}
- **Analyzed Frames**: {self.report_data['frames_analyzed']}
- **FPS**: {self.report_data.get('fps', 'N/A')}
- **Resolution**: {self.report_data.get('resolution', 'N/A')}

## Executive Summary

| Metric | Value |
|--------|-------|
| **Average Compliance Rate** | {stats.get('average_compliance_rate', 0):.1%} |
| **Overall Protection Rate** | {stats.get('overall_protection_rate', 0):.1%} |
| **Total People Detected** | {stats.get('total_person_detections', 0)} |
| **Total Protected** | {stats.get('total_protected_detections', 0)} |
| **Frames with People** | {stats.get('frames_with_people', 0)} |

## Compliance Statistics

- **Average Compliance**: {stats.get('average_compliance_rate', 0):.1%}
- **Minimum Compliance**: {stats.get('min_compliance_rate', 0):.1%} (worst frame)
- **Maximum Compliance**: {stats.get('max_compliance_rate', 0):.1%} (best frame)
- **Standard Deviation**: {stats.get('std_compliance_rate', 0):.3f}

## Detection Statistics

- **Average People per Frame**: {stats.get('average_people_per_frame', 0):.1f}
- **Total Person Detections**: {stats.get('total_person_detections', 0)}
- **Total Protected Detections**: {stats.get('total_protected_detections', 0)}

## Frame-by-Frame Breakdown

| Frame | Timestamp (s) | People | Protected | Compliance |
|-------|---------------|--------|-----------|------------|
"""
        
        for frame_data in self.report_data['compliance_by_frame'][:20]:  # Show first 20 frames
            frame_num = frame_data['frame_number']
            timestamp = frame_data['timestamp_sec']
            people = frame_data['total_people']
            protected = frame_data['protected_people']
            compliance = frame_data['compliance_rate']
            
            md_content += f"| {frame_num} | {timestamp:.2f} | {people} | {protected} | {compliance:.1%} |\n"
        
        if len(self.report_data['compliance_by_frame']) > 20:
            md_content += f"| ... | (showing first 20 of {len(self.report_data['compliance_by_frame'])} frames) | | | |\n"
        
        md_content += f"""

## Recommendations

"""
        
        avg_compliance = stats.get('average_compliance_rate', 0)
        if avg_compliance >= 0.9:
            md_content += "[PASS] Excellent Compliance: Average compliance is above 90%. Keep up good safety practices.\n"
        elif avg_compliance >= 0.7:
            md_content += "[WARN] Good Compliance: Average compliance is 70-90%. Continue monitoring and improving.\n"
        elif avg_compliance >= 0.5:
            md_content += "[WARN] Fair Compliance: Average compliance is 50-70%. Need improvement in safety practices.\n"
        else:
            md_content += "[FAIL] Poor Compliance: Average compliance is below 50%. Immediate action required!\n"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(md_content)
        
        print(f"[INFO] Markdown report saved: {output_path}")
    
    def save_report_csv(self, output_path="compliance_report.csv"):
        """Save frame-by-frame data as CSV."""
        import csv
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'frame_number', 'timestamp_sec', 'total_people', 
                'protected_people', 'compliance_rate'
            ])
            writer.writeheader()
            
            for frame_data in self.report_data['compliance_by_frame']:
                writer.writerow({
                    'frame_number': frame_data['frame_number'],
                    'timestamp_sec': f"{frame_data['timestamp_sec']:.2f}",
                    'total_people': frame_data['total_people'],
                    'protected_people': frame_data['protected_people'],
                    'compliance_rate': f"{frame_data['compliance_rate']:.3f}",
                })
        
        print(f"[INFO] CSV report saved: {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate Helmet Compliance Report")
    parser.add_argument("--video", type=str, default="assets/video1.mp4",
                       help="Path to video file")
    parser.add_argument("--model", type=str, default=None,
                       help="Path to trained helmet model")
    parser.add_argument("--sample-rate", type=int, default=1,
                       help="Process every Nth frame (1=all, 5=every 5th)")
    parser.add_argument("--output", type=str, default="compliance_report",
                       help="Output report filename prefix (without extension)")
    
    args = parser.parse_args()
    
    # Generate report
    generator = ComplianceReportGenerator(args.model)
    
    if Path(args.video).exists():
        report = generator.analyze_video(args.video, sample_rate=args.sample_rate)
        
        if report:
            # Save in multiple formats
            generator.save_report_json(f"{args.output}.json")
            generator.save_report_markdown(f"{args.output}.md")
            generator.save_report_csv(f"{args.output}.csv")
            
            print(f"\n✅ Reports saved with prefix: {args.output}")
    else:
        print(f"[ERROR] Video not found: {args.video}")
