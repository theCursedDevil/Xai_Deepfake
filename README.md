# Explainable Deepfake Detection (XceptionNet + GradCAM++ + PartitionSHAP)

An end-to-end, Mac-compatible (Apple Silicon MPS / CPU / CUDA) explainable AI system for deepfake image and video analysis. It combines **MTCNN face tracking**, **XceptionNet** binary detection (`model_v3.pth`), **GradCAM++** spatial saliency with blurred-baseline **Deletion/Insertion AUC**, full-resolution **299×299 PartitionSHAP**, a **dataset evaluation & leakage-check suite**, and a local **Web UI**.

---

## Features

- **Strict Checkpoint Loading**: Exact PyTorch `XceptionDeepfakeNet` architecture matching `model_v3.pth` (`288/288` tensors loaded with `strict=True` and `weights_only=True`).
- **Image & Video Support**: Uniform frame sampling across the entire video (`MAX_FRAMES = 16`) plus single-image inference (`.jpg`, `.png`, `.webp`, `.mp4`, `.mov`, `.avi`, `.mkv`).
- **Proportional Face Cropping & Tracking**: MTCNN detection with proportional bounding-box margins (`25%`) and cross-frame spatial continuity.
- **Faithful Visual Explanations**:
  - **GradCAM++** on the post-activation final spatial block (`base.0.final_block.conv2.act`), explaining each frame's predicted class, evaluated with **Deletion AUC (`DAUC ↓`)** and **Insertion AUC (`IAUC ↑`)** using a Gaussian-blur baseline.
  - **299×299 PartitionSHAP** with a hierarchical blur masker (`blur(32,32)`), producing signed attribution maps (Red = pushes toward `FAKE`, Blue = pushes toward `REAL`) and spatial **Gini Sparsity** / **Top-10% pixel coverage**.
- **Dataset Evaluation & Leakage Checks** (`evaluate.py`): Computes video-level **Accuracy, Balanced Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC**, Confusion Matrix, and checks CSV manifests for `video_id` / `identity_id` leakage across splits.
- **Local Web UI** (`app.py`): Zero-extra-dependency browser interface for uploading images/videos and inspecting verdicts, confidence scores, face crops, GradCAM++, and SHAP overlays.

---

## Project Structure

```text
Xai_Deepfake/
├── app.py                   # Local Web UI (http://127.0.0.1:8000)
├── main.py                  # CLI pipeline (--input OR --real / --fake)
├── evaluate.py              # Dataset evaluation + leakage checks + ROC/PR/CM plots
├── src/
│   ├── config.py            # Device auto-detection (CUDA/MPS/CPU) & hyperparameters
│   ├── frame_extractor.py   # Image loader & uniform video frame sampler
│   ├── face_detector.py     # MTCNN face detection, tracking, and proportional cropping
│   ├── xception_model.py    # XceptionDeepfakeNet (strict=True) + batched inference
│   ├── gradcam_xai.py       # GradCAM++ + Gaussian-blur DAUC & IAUC + dashboard
│   ├── shap_xai.py          # 299x299 PartitionSHAP + Gini sparsity + stability + dashboard
│   └── metrics_report.py    # JSON & comparison report generation
├── models/
│   └── model_v3.pth         # Pretrained XceptionNet weights
├── data/
│   ├── real_video.mp4       # Sample real video
│   └── fake_video.mp4       # Sample deepfake video
├── outputs/                 # Generated dashboards & metrics JSON
├── tests/                   # Unit & integration tests (unittest)
├── Dockerfile
└── requirements.txt
```

---

## Mac Setup & Running

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
> **Note for macOS:** `config.py` automatically detects Apple Silicon `mps` or `cpu`, and keeps MTCNN on `cpu` when using `mps` to avoid unsupported adaptive-pooling ops.

### 2. Launch the Local Web UI
```bash
python app.py
```
Open **http://127.0.0.1:8000** in your browser and upload an image or video.

### 3. CLI Mode
**Single image or video:**
```bash
python main.py --input path/to/sample.mp4 --out outputs/sample
```

**Real vs. Fake pair comparison:**
```bash
python main.py --real path/to/real.mp4 --fake path/to/fake.mp4 --out outputs
```

### 4. Dataset Evaluation
```bash
# Folder layout: dataset/real/* and dataset/fake/*
python evaluate.py --data-dir path/to/dataset --out outputs/eval

# Or CSV manifest with columns: path,label,video_id,identity_id,split
python evaluate.py --manifest path/to/manifest.csv --out outputs/eval
```

### 5. Run Tests
```bash
python -m unittest discover -s tests -v
```

---

## Metrics & Limitations

| Metric | Module | Direction | Meaning |
|---|---|---|---|
| **Accuracy / F1 / ROC-AUC** | `evaluate.py` | ↑ better | Video-level classification performance on labeled datasets |
| **DAUC** | GradCAM++ | ↓ better | Probability drop when salient pixels are replaced with Gaussian blur |
| **IAUC** | GradCAM++ | ↑ better | Probability rise when salient pixels are revealed on a blurred image |
| **Gini Sparsity / Top-10%** | PartitionSHAP | ↑ = focused | Spatial concentration of `|SHAP|` attributions across `299×299` pixels |

**Known Limitations:**
- XceptionNet operates frame-by-frame on cropped faces and does not model inter-frame temporal dynamics (e.g., audio-visual sync or blinking cadence).
- Cross-dataset domain shifts (e.g., DFDC-trained `model_v3.pth` evaluated on heavily compressed Celeb-DF clips or re-encoded thumbnails) can degrade calibration; threshold calibration and fine-tuning on the target domain are recommended before deployment.
