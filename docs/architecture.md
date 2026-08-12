# Deepfake Detection System Architecture & Technical Specifications

The **Indian Deepfake Detection System** implements a multi-layered computer vision and deep learning architecture designed for forensic media analysis.

---

## 🏛️ System Component Overview

```
                          ┌───────────────────────────┐
                          │   Media Input (Img/Vid)   │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │    MediaPipe FaceMesh     │
                          │   (468 Landmark Cropping) │
                          └─────────────┬─────────────┘
                                        │
             ┌──────────────────────────┴──────────────────────────┐
             ▼                                                     ▼
┌───────────────────────────┐                         ┌───────────────────────────┐
│ EfficientNet-B4 Backbone  │                         │     Xception Backbone     │
│  (Compound Scaling, 224)  │                         │  (Depthwise SepConv, 299) │
└────────────┬──────────────┘                         └────────────┬──────────────┘
             │                                                     │
             └──────────────────────────┬──────────────────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │ Soft-Voting Ensemble Engine│
                          └─────────────┬─────────────┘
                                        │
         ┌──────────────────────────────┼──────────────────────────────┐
         ▼                              ▼                              ▼
┌─────────────────┐           ┌───────────────────┐          ┌───────────────────┐
│ Grad-CAM Engine │           │ Region Analyzer   │          │ Forensic Report   │
│ (Feature Heatmaps)          │ (Facial Zones)    │          │ (ReportLab PDF)   │
└─────────────────┘           └───────────────────┘          └───────────────────┘
```

---

## 1. Feature Extraction & Face Tracking (`utils/face_regions.py`)
- **MediaPipe FaceMesh**: Detects 468 3D landmark coordinates on input facial bounding boxes.
- **Region Breakdown**: Partitions face geometry into 6 critical detection zones:
  - **Eyes & Eyebrows**: Checks for blink rate inconsistencies, iris reflections, boundary warping.
  - **Nose Bridge**: Checks for specular reflection artifacts and synthetic skin smoothing.
  - **Mouth & Lips**: Evaluates lip synchronization, teeth texture rendering, boundary blurs.
  - **Cheeks**: Checks color consistency and temporal flickering across frames.
  - **Forehead**: Analyzes skin pore texture resolution and lighting alignment.
  - **Jawline & Chin**: Evaluates face swap blend boundary artifacts.

---

## 2. Neural Network Architectures (`utils/predictor.py`)

### EfficientNet-B4
- **Parameter Count**: ~19.3M parameters.
- **Key Feature**: Compound scaling balancing network depth, width, and image resolution ($224 \times 224$).
- **Role**: High sensitivity to spatial artifacts, skin texture inconsistencies, and high-frequency noise patterns.

### Xception (Extreme Inception)
- **Parameter Count**: ~22.8M parameters.
- **Key Feature**: Depthwise separable convolutions decouples spatial and cross-channel correlations ($299 \times 299$).
- **Role**: Robust detection of structural facial geometry distortion and boundary blurs.

---

## 3. Ensemble Soft Voting (`utils/ensemble.py`)
Aggregates predictions using weighted confidence scoring:
$$P(\text{Fake}) = w_{\text{eff}} \cdot P_{\text{eff}}(\text{Fake}) + w_{\text{xcep}} \cdot P_{\text{xcep}}(\text{Fake})$$
Where weights $w_{\text{eff}} = 0.55$ and $w_{\text{xcep}} = 0.45$ were empirically calibrated on out-of-sample test splits.

---

## 4. Grad-CAM Explainability (`utils/gradcam.py`)
Calculates the gradient of score $y^c$ for class $c$ with respect to feature map activations $A^k$ of the final convolutional layer:
$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k} \alpha_k^c A^k \right)$$
Produces a color-mapped visual heatmap overlaying regions that contributed most significantly to the deepfake classification.
