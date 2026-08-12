# Dataset Directory & Preprocessing Guide

This document describes the expected dataset layout, preprocessing steps, and data splits for training and testing the **Indian Deepfake Detection System**.

> [!IMPORTANT]
> Raw training datasets and large image/video collections are excluded from git tracking via `.gitignore`. Store local dataset files following the structure detailed below.

---

## 📁 Expected Directory Structure

```
data/
├── README.md              # This documentation file
├── train/
│   ├── real/              # Authentic training images
│   └── fake/              # Synthetic / Deepfake training images
├── val/
│   ├── real/              # Validation real images
│   └── fake/              # Validation fake images
└── test/
    ├── real/              # Test real images
    └── fake/              # Test fake images
```

Sample test media used during local testing is stored under:
```
image/
├── real/                  # Authentic test samples & videos
└── fake/                  # Synthetic test samples
```

---

## 🔬 Benchmark & Training Datasets

1. **FaceForensics++ (FF++)**:
   - Contains 1,000 original video sequences manipulated with four automated face manipulation methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
   - *Licensing*: Non-commercial research license. Apply at the [FaceForensics GitHub page](https://github.com/ondyari/FaceForensics).
2. **Indian Deepfake Dataset**:
   - Curated dataset focusing on diverse Indian demographics, varied skin tones, traditional attire, studio and ambient lighting, and social media compression levels.
   - *Classes*: Real (Authentic) vs. Fake (Deepfake / AI Generated / Face Swapped).

---

## ⚙️ Data Preprocessing & Alignment

Before passing images into the models, the preprocessing pipeline (`utils/preprocess.py` & `utils/face_regions.py`) executes:

1. **Face Detection & Landmark Alignment**:
   - MediaPipe FaceMesh locates 468 3D facial landmarks.
   - Cropping bounding boxes centered on the face with a 20% margin.
2. **Resizing & Normalization**:
   - **EfficientNet-B4**: Resized to $224 \times 224$ pixels.
   - **Xception**: Resized to $299 \times 299$ pixels.
   - Channel normalization using ImageNet RGB mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
3. **Region Partitioning**:
   - Spatial extraction of 6 facial zones: **Eyes**, **Nose**, **Mouth**, **Cheeks**, **Forehead**, and **Jawline**.

---

## 📊 Train / Validation / Test Split Recommendation

| Split | Percentage | Purpose |
| :--- | :--- | :--- |
| **Train** | 70% | Model parameter optimization |
| **Validation** | 15% | Hyperparameter tuning & early stopping checkpointing |
| **Test** | 15% | Out-of-sample forensic metric evaluation |
