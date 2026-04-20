# Helmet Compliance Detection - Technical Guide

**Quick ref**: [README.md](README.md) | **Status**: ✅ Production Ready

## 🏗️ Architecture

```
Frame → [Person Detection] → [Helmet Detection] → [Matching Algorithm] → [Result]
        (YOLO COCO)        (Trained YOLOv8n)   (Spatial Logic)      (Compliance)
```

### Matching Algorithm

For each detected person, find the best matching helmet by checking:

1. **Vertical Position**: Helmet must be in head region (top 25-30% of person box)
2. **Horizontal Alignment**: Helmet within ±50% of person's horizontal center
3. **Spatial Overlap**: IoU (Intersection over Union) > 0.1 or helmet above person

## 🐍 API Reference

### HelmetComplianceDetector

```python
from scripts.helmet_compliance import HelmetComplianceDetector
import cv2

# Initialize
detector = HelmetComplianceDetector(
    helmet_model_path="runs/cap_detection/weights/best.pt",  # optional
    person_conf=0.5,      # person detection threshold (0-1)
    helmet_conf=0.25      # helmet detection threshold (0-1)
)

# Detect on single frame
frame = cv2.imread("image.jpg")
result = detector.detect_compliance(frame)

# Access results
print(result['total_people'])        # int
print(result['protected_people'])    # int
print(result['compliance_rate'])     # float 0-1 (75%)
print(result['people'][0]['wearing_helmet'])  # bool True/False
print(result['people'][0]['helmet_conf'])     # float 0-1
```

### Result Object

```python
{
    'people': [
        {
            'box': [x1, y1, x2, y2],         # pixels
            'conf': 0.95,                     # detection confidence
            'wearing_helmet': True,           # KEY OUTPUT
            'helmet_box': [x1, y1, x2, y2],  # None if no helmet
            'helmet_conf': 0.89               # None if no helmet
        }
    ],
    'helmets': [
        {
            'box': [x1, y1, x2, y2],
            'conf': 0.87,
            'person_id': 0                   # None if unmatched
        }
    ],
    'compliance_rate': 0.75,      # 75%
    'total_people': 4,
    'protected_people': 3
}
```

### Visualization

```python
# Create annotated image
output = detector.visualize_compliance(frame, result, show_stats=True)
cv2.imwrite("output.jpg", output)
cv2.imshow("Compliance", output)
```

## 🎬 Video Processing

```python
detector = HelmetComplianceDetector()
cap = cv2.VideoCapture("video.mp4")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Detect compliance
    result = detector.detect_compliance(frame)
    
    # Visualize
    output = detector.visualize_compliance(frame, result)
    cv2.imshow("Detection", output)
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## 📊 Report Generation

### Analyze Video
```python
from scripts.compliance_report import ComplianceReportGenerator

generator = ComplianceReportGenerator()
report = generator.analyze_video("video.mp4", sample_rate=5)

# Access report
print(report['average_compliance_rate'])     # 0.238
print(report['total_person_detections'])    # 20
print(report['frames_analyzed'])            # 21
```

### Save Reports
```python
generator.save_report_json("report.json")      # Raw data
generator.save_report_markdown("report.md")    # Executive summary
generator.save_report_csv("report.csv")        # Spreadsheet
```

## ⚙️ Configuration & Tuning

### Sensitivity Thresholds

**Higher detection** (catch more):
```python
detector = HelmetComplianceDetector(
    person_conf=0.3,    # Lower threshold
    helmet_conf=0.15    # Lower threshold
)
```

**Higher precision** (fewer false positives):
```python
detector = HelmetComplianceDetector(
    person_conf=0.7,    # Higher threshold
    helmet_conf=0.4     # Higher threshold
)
```

### Matching Strictness

Edit `scripts/helmet_compliance.py`, function `is_helmet_on_person()`:

**Stricter matching** (fewer false positives):
```python
head_y_max = person_y1 + person_height * 0.25     # Smaller head region
horizontal_tolerance = person_width * 0.3         # Stricter alignment
iou_threshold = 0.2                               # Higher IoU required
```

**Looser matching** (better recall):
```python
head_y_max = person_y1 + person_height * 0.4      # Larger head region
horizontal_tolerance = person_width * 0.7         # Looser alignment
iou_threshold = 0.05                              # Lower IoU required
```

## 🎯 Real-World Examples

### Example 1: Construction Site Monitoring

```python
detector = HelmetComplianceDetector()
alert_threshold = 0.8  # Alert if compliance < 80%

cap = cv2.VideoCapture("live_feed.mp4")
while True:
    ret, frame = cap.read()
    result = detector.detect_compliance(frame)
    
    if result['compliance_rate'] < alert_threshold:
        print(f"⚠️ ALERT: Compliance {result['compliance_rate']:.1%}")
        # Send notification to foreman
        send_alert(result)
```

### Example 2: Daily Report Generation

```bash
# Analyze daily footage
python scripts/compliance_report.py --video daily_footage.mp4

# Creates 3 files:
# - compliance_report.json (data)
# - compliance_report.md (summary)
# - compliance_report.csv (spreadsheet)
```

### Example 3: Database Logging

```python
import sqlite3
from datetime import datetime

db = sqlite3.connect("compliance.db")
detector = HelmetComplianceDetector()

# Create table
db.execute("""
    CREATE TABLE IF NOT EXISTS compliance_log (
        id INTEGER PRIMARY KEY,
        timestamp DATETIME,
        compliance REAL,
        people INTEGER,
        protected INTEGER
    )
""")

# Log results
while cap.isOpened():
    ret, frame = cap.read()
    result = detector.detect_compliance(frame)
    
    db.execute("""
        INSERT INTO compliance_log (timestamp, compliance, people, protected)
        VALUES (?, ?, ?, ?)
    """, (datetime.now(), result['compliance_rate'], 
          result['total_people'], result['protected_people']))
    db.commit()
```

## 🔍 Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| No helmets detected | Confidence too high | Lower `helmet_conf` to 0.15 |
| Helmets not matching | Threshold too strict | Decrease `head_y_max` or decrease `iou_threshold` |
| Many false positives | Model uncertainty | Increase `helmet_conf` to 0.35 |
| Slow performance | Processing all frames | Add `--sample-rate 5` flag |
| Memory issues | Large video | Process frame by frame, not all at once |
| GPU out of memory | Batch size | Use CPU or reduce image size |

## 📈 Performance Tuning

### Speed Optimization
```bash
# Process every 5th frame (5x faster)
python scripts/compliance_report.py --video video.mp4 --sample-rate 5

# Or in code:
for frame_idx, frame in enumerate(frames):
    if frame_idx % 5 != 0:
        continue
    result = detector.detect_compliance(frame)
```

### Accuracy Optimization
```python
# Use multiple models for ensemble
detector1 = HelmetComplianceDetector(helmet_conf=0.2)
detector2 = HelmetComplianceDetector(helmet_conf=0.3)

result1 = detector1.detect_compliance(frame)
result2 = detector2.detect_compliance(frame)

# Average or vote on compliance
avg_compliance = (result1['compliance_rate'] + result2['compliance_rate']) / 2
```

## 🎓 Understanding Metrics

### Compliance Rate
```
= People wearing helmets / Total people
= 3 protected out of 4 total
= 75%
```

### Detection Accuracy
- **Precision**: % of detected helmets that are correct
- **Recall**: % of actual helmets that were found
- **F1 Score**: Harmonic mean of precision and recall

### Matching Success
- **True Positives**: Helmet correctly matched to person wearing it
- **False Positives**: Non-helmet matched to person
- **False Negatives**: Helmet on person not detected

## 📚 File Reference

| Module | Lines | Purpose |
|--------|-------|---------|
| `helmet_compliance.py` | 450 | Core detection + matching |
| `enhanced_detection.py` | 400 | Video player + UI |
| `compliance_report.py` | 350 | Report generation |
| `train_model.py` | 150 | Model training |
| `test_trained_model.py` | 100 | Model validation |

## 🚀 Deployment Checklist

- [ ] Test on sample videos
- [ ] Adjust thresholds for your environment
- [ ] Set alert thresholds
- [ ] Configure database/logging
- [ ] Test with live camera feed
- [ ] Monitor performance metrics
- [ ] Set up backup/retention policy

## ✅ Validation

Run these to verify everything works:

```bash
# Test single frame
python scripts/helmet_compliance.py

# Test video
python scripts/enhanced_detection.py --video assets/video1.mp4

# Generate report
python scripts/compliance_report.py --video assets/video1.mp4
```

Expected results:
- ✅ Person detected in first frame
- ✅ Helmet detected with 80%+ confidence
- ✅ Correctly matched (person showing as protected)
- ✅ Reports generated in 3 formats

---

**Need more help?** See [README.md](README.md) for quick start or check code docstrings for API details.
