# config.py
# Central configuration for the Explainable Deepfake Detection pipeline.

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = str(BASE_DIR / "outputs")
XCEPTION_WEIGHTS = str(BASE_DIR / "models" / "model_v3.pth")

# ---------------------------------------------------------------------------
# Compute Device (Apple Silicon MPS / CUDA / CPU)
# ---------------------------------------------------------------------------
def get_device(preferred: str = "auto") -> str:
    """Resolve torch device cleanly for Mac (MPS/CPU), CUDA, or explicit override."""
    import torch

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# MTCNN on macOS MPS can hit float64/adaptive-pool unsupported ops; keep CPU on MPS.
def get_mtcnn_device(model_device: str) -> str:
    return "cpu" if model_device == "mps" else model_device


DEVICE = get_device()
BATCH_SIZE = 8

# ---------------------------------------------------------------------------
# Frame Extraction (uniformly sampled across the full video)
# ---------------------------------------------------------------------------
MAX_FRAMES = 16                # frames sampled uniformly across the whole video
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = 150

# ---------------------------------------------------------------------------
# Face Detection (MTCNN)
# ---------------------------------------------------------------------------
FACE_IMAGE_SIZE = 299
FACE_MARGIN_RATIO = 0.25       # proportional expansion around detected face bbox
MTCNN_MIN_FACE = 40

# ---------------------------------------------------------------------------
# Model & Decision Threshold
# ---------------------------------------------------------------------------
CLASSIFICATION_THRESHOLD = 0.50
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
GRADCAM_TARGET_LAYER = "base.0.final_block.conv2.act"

# ---------------------------------------------------------------------------
# Explainability — GradCAM++ & Deletion/Insertion Faithfulness
# ---------------------------------------------------------------------------
FAITHFULNESS_STEPS = 20
BLUR_KERNEL_SIZE = 31
BLUR_SIGMA = 11.0

# ---------------------------------------------------------------------------
# Explainability — SHAP (299x299 PartitionExplainer)
# ---------------------------------------------------------------------------
SHAP_MAX_EVALS = 150           # coalition evaluations per frame (299x299 superpixels)
SHAP_BLUR_KERNEL = "blur(32,32)"
SHAP_MAX_FRAMES = 3            # max frames explained with SHAP per video for fast Mac runs
SPARSITY_TOP_K = 0.10

# ---------------------------------------------------------------------------
# Visualization & Reproducibility
# ---------------------------------------------------------------------------
VIS_MAX_FRAMES = 8
RANDOM_SEED = 42
