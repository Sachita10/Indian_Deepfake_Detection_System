# Frequently Asked Questions (FAQ)

### Q1: What makes this detection system tailored for Indian Deepfakes?
**A**: Most public deepfake datasets rely heavily on Western facial structures and studio lighting. This system incorporates model checkpoints fine-tuned on Indian demographic data, accounting for varied skin tones, traditional attire/jewelry occlusion, ambient lighting, and high social media compression levels (WhatsApp, Telegram).

---

### Q2: Does the web app require an active Internet connection?
**A**: No. Once dependencies and model weight checkpoints are installed locally, the entire inference, Grad-CAM heatmap generation, facial region analysis, and PDF report creation pipeline runs 100% offline.

---

### Q3: What image and video formats are supported?
- **Images**: `.jpg`, `.png`, `.jpeg`, `.webp`, `.bmp`
- **Videos**: `.mp4`, `.avi`, `.mov`, `.mkv`

---

### Q4: How does the Ensemble model work?
**A**: The Ensemble engine combines predictions from both **EfficientNet-B4** (which excels at spatial texture anomalies) and **Xception** (which excels at structural face geometry distortions) using calibrated soft voting probabilities for maximum accuracy.

---

### Q5: Can I run this project without a GPU?
**A**: Yes. The system automatically detects available hardware and falls back to CPU execution if neither NVIDIA CUDA nor Apple Silicon MPS hardware acceleration is detected.

---

### Q6: How are PDF forensic reports generated?
**A**: The system utilizes ReportLab to compile prediction metrics, model comparisons, Grad-CAM visual heatmaps, MediaPipe facial landmark statistics, and timestamped forensic disclaimers into a downloadable PDF document.
