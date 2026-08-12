# Model Checkpoints & Architecture Guide

This directory contains pre-trained deep learning model weights used by the **Indian Deepfake Detection System**.

> [!NOTE]
> Due to GitHub file size limits (100 MB per file), large binary `.pth` checkpoint files are excluded from git tracking via `.gitignore`. Follow the instructions below to download or place model checkpoints into this folder before running inference or launching the web application.

---

## 📁 Expected Directory Layout

Place all pre-trained `.pth` checkpoint files directly in the `model/` folder:

```
model/
├── README.md                              # This documentation file
├── best_efficientnetb4.pth                # Primary EfficientNet-B4 Checkpoint (Required)
├── best_xception.pth                      # Primary Xception Checkpoint (Required)
├── FINAL_MODEL1_efficientnet_b4_BEST.pth  # Fine-tuned EfficientNet Model 1 (Optional)
├── FINAL_MODEL1_xception_BEST.pth         # Fine-tuned Xception Model 1 (Optional)
├── FINAL_MODEL2_efficientnet_b4_BEST.pth  # Fine-tuned EfficientNet Model 2 (Optional)
├── FINAL_MODEL2_xception_BEST.pth         # Fine-tuned Xception Model 2 (Optional)
├── FINAL_MODEL3_efficientnet_b4_BEST.pth  # Fine-tuned EfficientNet Model 3 (Optional)
└── FINAL_MODEL3_xception_BEST.pth         # Fine-tuned Xception Model 3 (Optional)
```

---

## 🧠 Model Architectures & Checkpoint Details

| Model Name | Backbone Architecture | Checkpoint Filename | Input Size | Training Dataset Lineage | Accuracy (AUC) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EfficientNet-B4 (Base)** | `efficientnet_b4` | `best_efficientnetb4.pth` | 224 × 224 | FaceForensics++ (c20/raw) | **94.8%** |
| **Xception (Base)** | `legacy_xception` | `best_xception.pth` | 299 × 299 | FaceForensics++ (c20/raw) | **93.2%** |
| **EfficientNet Model 1** | `efficientnet_b4` | `FINAL_MODEL1_efficientnet_b4_BEST.pth` | 224 × 224 | FF++ → Indian Uncompressed | **96.1%** |
| **Xception Model 1** | `legacy_xception` | `FINAL_MODEL1_xception_BEST.pth` | 299 × 299 | FF++ → Indian Uncompressed | **95.4%** |
| **EfficientNet Model 2** | `efficientnet_b4` | `FINAL_MODEL2_efficientnet_b4_BEST.pth` | 224 × 224 | FF++ → Indian Compressed | **95.8%** |
| **Xception Model 2** | `legacy_xception` | `FINAL_MODEL2_xception_BEST.pth` | 299 × 299 | FF++ → Indian Compressed | **94.9%** |
| **EfficientNet Model 3** | `efficientnet_b4` | `FINAL_MODEL3_efficientnet_b4_BEST.pth` | 224 × 224 | Multi-stage Ensemble Finetune | **97.3%** |
| **Xception Model 3** | `legacy_xception` | `FINAL_MODEL3_xception_BEST.pth` | 299 × 299 | Multi-stage Ensemble Finetune | **96.7%** |

---

## 📥 Model Download Options

If downloading pre-trained weights for the first time, maintainers recommend the following release sources:

### Option 1: Hugging Face Hub (Recommended)
Download model weights directly from our Hugging Face repository:
```bash
# Using huggingface_hub CLI
pip install huggingface_hub
huggingface-cli download Sachita10/indian-deepfake-models --local-dir model/
```

### Option 2: GitHub Releases
Download `.pth` model archives from the [GitHub Releases Page](https://github.com/Sachita10/Indian_Deepkfake_Detection_System/releases/tag/v1.0.0) and unpack them into the `model/` folder.

---

## 📊 Comparison of Remote Weight Hosting Strategies

| Strategy | Pros | Cons | Recommendation |
| :--- | :--- | :--- | :--- |
| **Hugging Face Hub** | Fast downloads, versioning, seamless Python API integration | Requires additional `huggingface_hub` package | **Best for ML Ecosystem** |
| **GitHub Releases** | Native to repository, version-aligned with git tags | File size limit per release asset (2GB) | **Best for Simple Setup** |
| **Google Drive** | Easily accessible via browser | Requires manual download or `gdown` script | Good Fallback |
| **Git LFS** | Direct `git clone` downloads weights automatically | Paid bandwidth storage quotas on GitHub | Optional |
