# Complete Installation & Environment Setup Guide

This guide provides step-by-step instructions for installing and running the **Indian Deepfake Detection System** on Linux, macOS (Intel & Apple Silicon), and Windows.

---

## 📋 Prerequisites

Ensure your development environment meets the following specifications:

- **Python**: Version 3.10 or 3.11 (3.10+ recommended)
- **Git**: Installed and configured
- **RAM**: Minimum 8 GB (16 GB recommended for video inference)
- **Hardware Acceleration (Optional)**:
  - **NVIDIA GPU**: CUDA 11.8 / 12.1+ for accelerated PyTorch tensor operations
  - **Apple Silicon**: Metal Performance Shaders (MPS) acceleration on M1/M2/M3/M4 Macs

---

## 🚀 Step-by-Step Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/Sachita10/Indian_Deepkfake_Detection_System.git
cd Indian_Deepkfake_Detection_System
```

---

### Step 2: Set Up Virtual Environment

#### macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

#### Windows (Command Prompt / PowerShell):
```cmd
python -m venv venv
venv\Scripts\activate
```

---

### Step 3: Upgrade Package Manager & Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

### Step 4: Download Pre-trained Model Checkpoints
Download the required `.pth` checkpoint files as described in [model/README.md](../model/README.md) and verify they are stored in the `model/` folder:

- `model/best_efficientnetb4.pth`
- `model/best_xception.pth`

---

### Step 5: Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Edit `.env` to configure Flask secret keys or optional MySQL database URI settings. If no MySQL server is running, the system automatically falls back to local SQLite storage in `instance/database.db`.

---

### Step 6: Initialize Database & Run Server
```bash
# Database tables initialize automatically on app startup
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```
