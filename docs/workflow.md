# Project Workflow & Analysis Pipeline

This document describes the end-to-end user workflow and the internal processing pipeline executed during a deepfake analysis session.

---

## 🔄 User Workflow

```
                     ┌─────────────────────────────────┐
                     │        User Registers /          │
                     │        Logs Into Dashboard       │
                     └────────────────┬────────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │   Upload Image or Video File    │
                     │  (.jpg .png .mp4 .mov .avi)     │
                     └────────────────┬────────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │   Select Detection Mode:         │
                     │   EfficientNet / Xception /      │
                     │   Ensemble (Auto or Manual)      │
                     └────────────────┬────────────────┘
                                      │
                         ┌────────────┴────────────┐
                         ▼                         ▼
               ┌──────────────────┐     ┌──────────────────────┐
               │  Image Pipeline  │     │   Video Pipeline     │
               │  Face Detection  │     │ Frame Extraction      │
               │  Preprocessing   │     │ Keyframe Sampling     │
               │  Model Inference │     │ Batch Inference       │
               │  Grad-CAM        │     │ Aggregation           │
               └────────┬─────────┘     └───────────┬──────────┘
                        │                           │
                        └─────────────┬─────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │    Facial Region Risk Analysis  │
                     │   (MediaPipe FaceMesh Zones)    │
                     └────────────────┬────────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │  Forensic Reasoning Generator   │
                     │  (Rule-based Interpretations)   │
                     └────────────────┬────────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │   PDF Forensic Report Created   │
                     │ (ReportLab: Charts, Heatmaps,   │
                     │   Annexures, Region Analysis)   │
                     └────────────────┬────────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │  Result Stored in DB & Displayed│
                     │  on User Dashboard (My Analyses)│
                     └─────────────────────────────────┘
```

---

## 🎯 Key Decision Points

1. **Face Detected vs. Not Detected**: If MediaPipe FaceMesh detects no face landmarks, the system skips regional analysis and runs full-frame inference only.
2. **Image vs. Video**: Image input runs a single-pass pipeline. Video input triggers keyframe extraction and aggregated confidence scoring across sampled frames.
3. **Model Selection**: Users may override the default ensemble mode and run inference against a specific fine-tuned checkpoint via the web UI settings panel.
