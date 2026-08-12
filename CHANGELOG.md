# Changelog

All notable changes to the **Indian Deepfake Detection System** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] - 2026-08-12

### Added
- **Core Model Engines**: Integrated pre-trained EfficientNet-B4 and Xception PyTorch models fine-tuned on FaceForensics++ and Indian Deepfake datasets.
- **Ensemble Inference Engine**: Weighted soft-voting classifier aggregating multi-model prediction probabilities.
- **Visual Explainability (Grad-CAM)**: Layer-level gradient-weighted class activation maps highlighting visual artifact zones.
- **Facial Landmark & Anomaly Parsing**: MediaPipe FaceMesh extraction partitioning faces into 6 key regions (Eyes, Nose, Mouth, Cheeks, Forehead, Jaw) with local deepfake risk scores.
- **Video Analysis Pipeline**: Frame extraction, keyframe sampling, and video-wide forensic confidence aggregation.
- **Automated PDF Forensic Reports**: ReportLab integration generating professional PDF audit documents complete with executive summaries, visual heatmaps, and region breakdowns.
- **Flask Web Application**: User authentication (SQLAlchemy, Flask-Login, Passlib/Werkzeug security), dashboard for historical analysis, interactive UI components, and theme support.
- **Documentation & CI**: Production GitHub repository setup, comprehensive technical guides (`docs/`), Issue & PR templates, and GitHub Actions CI workflow.

---

[1.0.0]: https://github.com/Sachita10/Indian_Deepkfake_Detection_System/releases/tag/v1.0.0
