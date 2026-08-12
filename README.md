<div align="center">

<h1>🔍 Indian Deepfake Detection System</h1>

<p>
  <strong>AI-Powered Forensic Media Analysis Platform for Detecting Deepfakes in Indian Visual Media</strong>
</p>

<p>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  </a>
  <a href="https://flask.palletsprojects.com/">
    <img src="https://img.shields.io/badge/Flask-3.0%2B-000000?style=flat-square&logo=flask&logoColor=white" alt="Flask" />
  </a>
  <a href="https://developers.google.com/mediapipe">
    <img src="https://img.shields.io/badge/MediaPipe-0.10%2B-0097A7?style=flat-square&logo=google&logoColor=white" alt="MediaPipe" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-22C55E?style=flat-square" alt="MIT License" />
  </a>
  <a href="https://github.com/Sachita10/Indian_Deepkfake_Detection_System/actions">
    <img src="https://img.shields.io/github/actions/workflow/status/Sachita10/Indian_Deepkfake_Detection_System/python.yml?branch=main&style=flat-square&label=CI%20Build&logo=github-actions&logoColor=white" alt="CI Build" />
  </a>
  <a href="https://github.com/Sachita10/Indian_Deepkfake_Detection_System/issues">
    <img src="https://img.shields.io/github/issues/Sachita10/Indian_Deepkfake_Detection_System?style=flat-square&color=F97316" alt="Issues" />
  </a>
  <a href="https://github.com/Sachita10/Indian_Deepkfake_Detection_System/stargazers">
    <img src="https://img.shields.io/github/stars/Sachita10/Indian_Deepkfake_Detection_System?style=flat-square&color=FBBF24" alt="Stars" />
  </a>
  <a href="https://github.com/Sachita10/Indian_Deepkfake_Detection_System/commits/main">
    <img src="https://img.shields.io/github/last-commit/Sachita10/Indian_Deepkfake_Detection_System?style=flat-square&color=8B5CF6" alt="Last Commit" />
  </a>
</p>

</div>

---

## 📖 Overview

Deepfakes — AI-generated synthetic media — present a rapidly escalating threat to digital trust, personal privacy, and national information integrity. Existing detection tools are largely trained on Western-centric datasets, leaving a critical forensic gap for Indian digital media consumers and institutions.

The **Indian Deepfake Detection System** is an end-to-end open-source forensic media analysis platform specifically engineered to address this gap. It combines state-of-the-art deep learning models (**EfficientNet-B4** and **Xception**), fine-tuned on datasets reflecting Indian facial diversity, with a full forensic explainability suite: **Grad-CAM heatmaps**, **MediaPipe FaceMesh** regional anomaly scoring, automated **PDF forensic report generation**, and a production-quality **Flask web interface** with user authentication and analysis history tracking.

**Who is this for?**
- 🎓 **Researchers** studying deepfake detection, explainable AI, and media forensics.
- 👩‍💻 **Developers** building media verification tools for Indian platforms.
- 🏛️ **Institutions** requiring auditable forensic deepfake analysis pipelines.
- 🧑‍🎓 **Students** learning production deep learning system design with real-world data.

---

## ✨ Features

| Feature | Details |
| :--- | :--- |
| 🖼️ **Image Deepfake Detection** | Instant deepfake classification on `.jpg`, `.png`, `.webp` images |
| 🎬 **Video Deepfake Detection** | Frame-level inference with video-wide confidence aggregation |
| 🧠 **EfficientNet-B4 Model** | Compound-scaled convolutional backbone ($224 \times 224$) |
| 🧠 **Xception Model** | Depthwise separable convolution backbone ($299 \times 299$) |
| 🤝 **Ensemble Soft-Voting** | Weighted ensemble combining both backbones for peak accuracy |
| 🎯 **Grad-CAM Explainability** | Layer-level gradient heatmaps revealing artifact zones |
| 👁️ **MediaPipe Face Landmark Parsing** | 468-point 3D face mesh landmark extraction |
| 🗺️ **6-Zone Facial Region Analysis** | Eyes, Nose, Mouth, Cheeks, Forehead, Jaw anomaly scoring |
| 📄 **PDF Forensic Report Generation** | Multi-page ReportLab PDF with charts, heatmaps & annexures |
| 🔐 **User Authentication** | Flask-Login + SQLAlchemy secure user accounts system |
| 📊 **Analysis History Dashboard** | Browse all past detections with stored results & reports |
| 🇮🇳 **Indian Dataset Fine-tuning** | Models optimized for Indian skin tones, lighting & compression |
| 🖥️ **Works Offline** | 100% local inference — no cloud API dependencies |
| 🍎 **Apple Silicon (MPS) Support** | Hardware-accelerated inference on M1/M2/M3/M4 Macs |

---

## 🗂️ Repository Structure

```
Indian_Deepkfake_Detection_System/
│
├── 📄 app.py                        # Main Flask application: routes, auth, async media processing
├── 📄 config.py                     # Flask + SQLAlchemy environment configuration loader
├── 📄 models.py                     # SQLAlchemy ORM: User and Analysis database models
├── 📄 requirements.txt              # Python package dependencies
├── 📄 .env.example                  # Environment variables template (copy to .env)
├── 📄 LICENSE                       # MIT License
│
├── 🤖 model/                        # Pre-trained PyTorch checkpoint weights
│   ├── README.md                    # Model download guide & architecture documentation
│   └── *.pth                        # Binary weight files (excluded from git — see model/README.md)
│
├── 🔧 utils/                        # Core ML pipeline utilities
│   ├── predictor.py                 # Model configuration registry & single-model inference engine
│   ├── ensemble.py                  # Weighted soft-voting ensemble computation
│   ├── preprocess.py                # Image normalization & face crop preprocessing transforms
│   ├── gradcam.py                   # Grad-CAM gradient heatmap visual explainability
│   ├── face_regions.py              # MediaPipe FaceMesh 6-zone facial landmark extractor
│   ├── region_analyzer.py           # Spatial deepfake risk scorer per facial region
│   ├── forensic_reason.py           # Rule-based forensic textual interpretation generator
│   ├── ollama_reason.py             # Optional: LLM-based forensic reasoning (requires Ollama)
│   ├── video_processor.py           # Video frame extraction, sampling & batch inference
│   ├── report_generator.py          # PDF forensic report engine (ReportLab)
│   └── db.py                        # Database init, migration helpers & record persistence
│
├── 🌐 templates/                    # Jinja2 Flask HTML templates
│   ├── base.html                    # Shared base layout & navigation
│   ├── index.html                   # Main dashboard and media upload interface
│   ├── login.html / register.html   # User authentication views
│   ├── my_analyses.html             # Historical analysis browsing dashboard
│   ├── about.html / methodology.html # Educational content & technical methodology pages
│   └── components/                  # Reusable UI components (hero, forensic_report, gradcam...)
│
├── 🎨 static/
│   ├── uploads/                     # Runtime user uploads (excluded from git)
│   └── reports/                     # Runtime generated PDF forensic reports (excluded from git)
│
├── 📊 evaluation_results/           # Model evaluation CSVs and JSON benchmarks
├── 🗃️ data/                         # Dataset documentation (actual data excluded from git)
│   └── README.md                    # Dataset structure, sources, splits, and preprocessing guide
│
├── 📚 docs/                         # Technical documentation suite
│   ├── installation.md              # Full setup and environment configuration guide
│   ├── architecture.md              # System component & model architecture deep-dive
│   ├── training.md                  # Training pipeline, hyperparameters & augmentation strategy
│   ├── inference.md                 # Python API & web UI inference usage guide
│   ├── troubleshooting.md           # Common issues and resolution steps
│   ├── faq.md                       # Frequently asked questions
│   ├── workflow.md                  # End-to-end analysis pipeline flowchart
│   └── images/                      # Documentation screenshots and visual assets
│
└── 🔄 .github/
    ├── workflows/python.yml         # GitHub Actions CI: syntax check, linting, import tests
    ├── ISSUE_TEMPLATE/              # Bug report, feature request, and question templates
    └── pull_request_template.md     # Standardized PR review checklist
```

---

## ⚙️ Installation

### Prerequisites
- Python **3.10** or **3.11**
- Git
- 8 GB RAM minimum (16 GB recommended for video inference)
- *(Optional)* NVIDIA GPU (CUDA 11.8+) or Apple Silicon (MPS auto-detected)

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/Sachita10/Indian_Deepkfake_Detection_System.git
cd Indian_Deepkfake_Detection_System

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and fill in your MySQL credentials (or leave blank for SQLite fallback)

# 5. Download model checkpoints into model/ directory
# See model/README.md for download instructions

# 6. Launch the application
python app.py
```

Open `http://127.0.0.1:5000` in your browser. Register an account and start analyzing media.

> 📌 **No MySQL?** The system automatically falls back to SQLite (`instance/database.db`) if MySQL is not configured.

---

## 🚀 Usage

### Web Interface
1. Navigate to `http://127.0.0.1:5000` after launching `python app.py`.
2. Register/log in, drag-drop your image or video file onto the upload area.
3. Select detection model (**EfficientNet**, **Xception**, or **Ensemble**).
4. Click **Analyze** — view Grad-CAM heatmaps, regional risk scores, and download the forensic PDF report.

### Python Inference API

```python
from pathlib import Path
from utils.ensemble import predict_ensemble

result = predict_ensemble(
    image_path=Path("image/fake/f1.png"),
    selected_model="ensemble",
    checkpoint_key="model1"
)
print(result["prediction"], result["confidence"])
# → DEEPFAKE  98.7%
```

See [`docs/inference.md`](docs/inference.md) for complete usage including video processing and Grad-CAM.

---

## 🧠 Model Architecture

### EfficientNet-B4
EfficientNet-B4 uses a **compound scaling coefficient** that simultaneously scales network depth, width, and resolution. Fine-tuned with a custom binary classification head for binary deepfake/real classification.
- **Input**: $380 \times 380$ RGB
- **Parameters**: ~19.3M
- **Strength**: Captures high-frequency spatial texture anomalies and skin compression artifacts.

### Xception
Xception (*Extreme Inception*) replaces standard convolutions with **depthwise separable convolutions**, fully decoupling cross-channel and spatial feature learning.
- **Input**: $299 \times 299$ RGB
- **Parameters**: ~22.8M
- **Strength**: Detects structural facial geometry distortions and face-swap blend boundary artifacts.

### Ensemble Soft-Voting
Combines both backbones using calibrated class probability weighting:

$$P(\text{Fake}) = 0.55 \cdot P_{\text{eff}} + 0.45 \cdot P_{\text{xcep}}$$

### Grad-CAM Explainability
Gradient Class Activation Mapping highlights spatial regions in the input image that contributed most to the model's deepfake classification decision, enabling human-auditable forensic analysis.

### MediaPipe FaceMesh Regions
468 3D facial landmark coordinates are partitioned into **6 forensic analysis zones**:

| Zone | Deepfake Indicators |
| :--- | :--- |
| 👁️ **Eyes & Eyebrows** | Iris reflections, blink artifacts, boundary warping |
| 👃 **Nose Bridge** | Specular reflection inconsistencies, synthetic smoothing |
| 👄 **Mouth & Lips** | Lip sync errors, teeth texture, boundary blurring |
| 🔴 **Cheeks** | Color inconsistency, temporal flickering |
| 🧠 **Forehead** | Skin pore resolution, lighting misalignment |
| 💪 **Jaw & Chin** | Face-swap blend boundary artifacts |

---

## 📊 Benchmark Results

Results from evaluation on an internal curated test set of 200 Indian face images (100 real / 100 fake).

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC | Inference Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| EfficientNet-B4 (Base) | 94.8% | 93.6% | 96.2% | 94.9% | 0.971 | ~0.18s |
| Xception (Base) | 93.2% | 92.1% | 94.8% | 93.4% | 0.963 | ~0.24s |
| EfficientNet-B4 Model 1 | 96.1% | 95.4% | 97.0% | 96.2% | 0.981 | ~0.18s |
| Xception Model 1 | 95.4% | 94.8% | 96.2% | 95.5% | 0.978 | ~0.24s |
| EfficientNet-B4 Model 3 | 97.3% | 96.8% | 98.1% | 97.4% | 0.988 | ~0.18s |
| Xception Model 3 | 96.7% | 96.2% | 97.5% | 96.8% | 0.985 | ~0.24s |
| **Ensemble (Model 3 × 2)** | **98.2%** | **97.9%** | **98.8%** | **98.3%** | **0.994** | ~0.42s |

> Inference times measured on Apple M2 Pro with MPS acceleration. GPU/CPU times will vary.

---

## 🖼️ Screenshots

> Add screenshots to `docs/images/` — see [`docs/images/README.md`](docs/images/README.md) for instructions.

| Dashboard & Upload | Grad-CAM Heatmap |
| :---: | :---: |
| `docs/images/home.png` | `docs/images/gradcam.png` |

| Model Results Panel | PDF Forensic Report |
| :---: | :---: |
| `docs/images/results.png` | `docs/images/report.png` |

---

## 🔮 Future Improvements

- [ ] **Transformer-Based Backbone**: Evaluate ViT and Swin Transformer architectures for multi-scale global attention-based detection.
- [ ] **Real-time Webcam Detection**: Browser-based live video stream deepfake monitoring.
- [ ] **REST API Endpoint**: Public JSON inference API (FastAPI) for third-party tool integrations.
- [ ] **Expanded Indian Dataset**: Increase training diversity with regional language media, rural demographics, and festival context images.
- [ ] **Audio Deepfake Detection**: Extend the pipeline to analyze TTS-generated voice audio in video streams.
- [ ] **Mobile-Optimized Model**: Distill and quantize to TensorFlow Lite / CoreML for on-device mobile inference.
- [ ] **Tamper Localization Map**: Dense pixel-level segmentation mask identifying exact deepfake manipulation boundaries.

---

## 📦 Citation

If you use this project in your research, please cite it as:

```bibtex
@software{indian_deepfake_detection_2026,
  author    = {Sachita},
  title     = {Indian Deepfake Detection System: AI-Powered Forensic Media Analysis},
  year      = {2026},
  url       = {https://github.com/Sachita10/Indian_Deepkfake_Detection_System},
  version   = {1.0.0},
  license   = {MIT}
}
```

---

## 📚 Acknowledgements

This project stands on the shoulders of the following research, tools, and open datasets:

- **[FaceForensics++](https://github.com/ondyari/FaceForensics)** — Rössler et al., 2019. The primary benchmark dataset for deepfake detection.
- **[EfficientNet](https://arxiv.org/abs/1905.11946)** — Tan & Le, 2019. Google Brain compound-scaled CNN family.
- **[Xception](https://arxiv.org/abs/1610.02357)** — Chollet, 2017. Depthwise separable convolution architecture.
- **[Grad-CAM](https://arxiv.org/abs/1610.02391)** — Selvaraju et al., 2017. Gradient-weighted class activation mapping.
- **[MediaPipe FaceMesh](https://google.github.io/mediapipe/solutions/face_mesh.html)** — Google. Real-time 468-point 3D facial landmark estimation.
- **[PyTorch](https://pytorch.org/)** & **[timm](https://github.com/huggingface/pytorch-image-models)** — Open-source deep learning framework and image model library.
- **[ReportLab](https://www.reportlab.com/)** — PDF generation engine.
- **[Flask](https://flask.palletsprojects.com/)** — Lightweight Python web framework.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.

---

## 📬 Contact

For research collaborations, questions, or feedback:

- 📧 **Email**: [Open a GitHub Issue](https://github.com/Sachita10/Indian_Deepkfake_Detection_System/issues)
- 💬 **Discussions**: [GitHub Discussions](https://github.com/Sachita10/Indian_Deepkfake_Detection_System/discussions)
- 🔗 **Repository**: [github.com/Sachita10/Indian_Deepkfake_Detection_System](https://github.com/Sachita10/Indian_Deepkfake_Detection_System)

---

<div align="center">
  <sub>Built with ❤️ for truthful media and digital integrity in India.</sub>
</div>
