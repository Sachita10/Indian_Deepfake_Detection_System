# Inference & Prediction Usage Guide

This guide details how to run deepfake detection inference on images and videos using both Python scripts and the web interface.

---

## 💻 Programmatic Inference (Python API)

### Single Image Inference

```python
from pathlib import Path
from utils.predictor import predict_single_image
from utils.ensemble import predict_ensemble
from utils.gradcam import generate_gradcam

# Path to input image
image_path = Path("image/fake/f1.png")

# 1. Single Model Inference (EfficientNet-B4)
result = predict_single_image(
    image_path=image_path,
    architecture="efficientnet_b4",
    checkpoint_key="base"
)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2f}%")
print(f"Probabilities - Real: {result['probabilities']['real']:.4f}, Fake: {result['probabilities']['fake']:.4f}")

# 2. Ensemble Inference
ensemble_result = predict_ensemble(
    image_path=image_path,
    selected_model="ensemble",
    checkpoint_key="model1"
)

print(f"Ensemble Prediction: {ensemble_result['prediction']} ({ensemble_result['confidence']:.2f}%)")

# 3. Generate Grad-CAM Heatmap
heatmap_path = Path("static/uploads/heatmap.jpg")
generate_gradcam(
    image_path=image_path,
    output_path=heatmap_path,
    architecture="efficientnet_b4"
)
```

---

### Video Forensic Processing

```python
from pathlib import Path
from utils.video_processor import process_video

video_path = Path("image/real/test_video.mp4")

# Process video across extracted keyframes
video_results = process_video(
    video_path=video_path,
    architecture="efficientnet_b4",
    checkpoint_key="base",
    frame_interval=15  # Sample 1 frame every 15 frames
)

print(f"Overall Video Class: {video_results['overall_prediction']}")
print(f"Aggregated Confidence: {video_results['overall_confidence']:.2f}%")
print(f"Total Frames Analyzed: {video_results['total_frames_analyzed']}")
```

---

## 🌐 Web Interface Inference

1. Start the Flask application: `python app.py`
2. Open `http://127.0.0.1:5000` in your web browser.
3. Drag & drop an image (`.jpg`, `.png`, `.jpeg`, `.webp`) or video (`.mp4`, `.avi`, `.mov`).
4. Select target architecture: **EfficientNet-B4**, **Xception**, or **Ensemble Model**.
5. Click **Analyze Media**.
6. View interactive Grad-CAM heatmap, regional anomaly score, and download the full **PDF Forensic Report**.
