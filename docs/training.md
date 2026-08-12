# Model Training & Fine-Tuning Guide

This document explains the training pipeline, hyperparameter configurations, loss functions, and data augmentation strategies used to train models in the **Indian Deepfake Detection System**.

---

## 🏋️ Training Pipeline Overview

Training is performed in two primary stages:

1. **Pre-training on FaceForensics++ (FF++)**:
   - Initial weights trained on 1,000 video sequences (c20 compressed & raw).
   - Establishes general deepfake feature representations (FaceSwap, Deepfakes, Face2Face, NeuralTextures).
2. **Target Domain Fine-Tuning (Indian Deepfake Dataset)**:
   - Fine-tuned on Indian face media to adapt models to specific skin tones, lighting conditions, traditional jewelry/attire, and compression profiles.

---

## ⚙️ Hyperparameters & Optimization

| Hyperparameter | EfficientNet-B4 | Xception |
| :--- | :--- | :--- |
| **Optimizer** | AdamW | AdamW |
| **Base Learning Rate** | $1 \times 10^{-4}$ | $1 \times 10^{-4}$ |
| **Weight Decay** | $1 \times 10^{-2}$ | $1 \times 10^{-2}$ |
| **LR Scheduler** | CosineAnnealingLR ($T_{\max}=20$) | ReduceLROnPlateau ($\text{patience}=3$) |
| **Batch Size** | 32 | 16 |
| **Loss Function** | Binary Cross-Entropy (BCE) with Logits | BCE with Logits |
| **Epochs** | 25 | 25 |

---

## 🎨 Data Augmentation Strategy

To prevent overfitting to synthetic generation artifacts, the pipeline employs heavy online augmentations:

- **Random Horizontal Flip**: $p=0.5$
- **Color Jitter**: Brightness $\pm 0.2$, Contrast $\pm 0.2$, Saturation $\pm 0.2$, Hue $\pm 0.05$
- **JPEG Compression Artifact Simulation**: Quality compression factor between $[50, 95]$
- **Gaussian Blur**: Kernel size $3 \times 3$ or $5 \times 5$, $\sigma \in [0.1, 2.0]$
- **Image Rotation**: $\pm 15^\circ$

---

## 📈 Model Evaluation Metrics

Models are evaluated on test splits using:

- **Binary Classification Accuracy**
- **Precision, Recall, F1-Score**
- **Receiver Operating Characteristic — Area Under Curve (ROC-AUC)**
- **Log Loss / BCE Loss**
