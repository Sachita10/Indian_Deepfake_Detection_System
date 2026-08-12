# Troubleshooting Guide

Common issues encountered when setting up or running the **Indian Deepfake Detection System**, along with step-by-step resolution steps.

---

## 🛠️ Common Errors & Fixes

### 1. `FileNotFoundError: Checkpoint file not found: model/best_efficientnetb4.pth`

**Cause**: The model weight `.pth` files are missing from the `model/` directory.
**Fix**: Follow the download instructions in [model/README.md](../model/README.md) to place the required `.pth` checkpoint files into the `model/` directory.

---

### 2. `PyMySQL.err.OperationalError: (2003, "Can't connect to MySQL server")`

**Cause**: MySQL service is not running or invalid connection credentials in `.env`.
**Fix**:
- Ensure MySQL is running (`sudo service mysql status` or `brew services list`).
- Verify credentials in `.env`.
- Alternatively, leave MySQL stopped; the application will automatically log a warning and fall back to local SQLite database storage (`instance/database.db`).

---

### 3. `RuntimeError: MPS backend out of memory` / `CUDA out of memory`

**Cause**: Hardware GPU memory limit exceeded during large video frame batch processing.
**Fix**:
- Increase `frame_interval` in video processing settings (e.g. sample every 30 frames instead of 10).
- Force CPU fallback by setting environment variable `CUDA_VISIBLE_DEVICES=""` or editing device configuration in `utils/predictor.py`.

---

### 4. `AttributeError: module 'mediapipe' has no attribute 'solutions'`

**Cause**: Incompatible MediaPipe package installation.
**Fix**:
```bash
pip uninstall mediapipe
pip install mediapipe==0.10.14
```

---

### 5. PDF Generation Fails with `reportlab.graphics.shapes.DrawingError`

**Cause**: Missing system font support or invalid temporary image filepath passed to ReportLab.
**Fix**:
- Ensure `Pillow` is installed and functional (`pip install --upgrade Pillow`).
- Verify `static/reports/` and `static/uploads/` directories exist and are writable (`chmod -R 755 static/`).
