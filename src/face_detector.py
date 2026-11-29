# face_detector.py
# MTCNN face detection with proportional bounding-box margins and
# temporal center tracking across video frames.

from __future__ import annotations

import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN

from . import config


def build_mtcnn(device: str | None = None) -> MTCNN:
    """Instantiate MTCNN on CPU/CUDA (CPU is used automatically on Apple Silicon MPS)."""
    mtcnn_device = config.get_mtcnn_device(device or config.DEVICE)
    return MTCNN(
        image_size=config.FACE_IMAGE_SIZE,
        min_face_size=config.MTCNN_MIN_FACE,
        keep_all=True,
        device=mtcnn_device,
        post_process=False,
    )


def _select_face_box(
    boxes: np.ndarray,
    probs: np.ndarray,
    prev_center: tuple[float, float] | None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Pick the highest-confidence face, favoring spatial continuity across frames."""
    valid = [i for i, p in enumerate(probs) if p is not None and p >= 0.7]
    if not valid:
        valid = list(range(len(boxes)))

    if prev_center is None or len(valid) == 1:
        best = max(valid, key=lambda i: float(probs[i] or 0.0))
    else:
        px, py = prev_center
        def _score(i: int) -> float:
            x1, y1, x2, y2 = boxes[i]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            dist = np.hypot(cx - px, cy - py)
            conf = float(probs[i] or 0.0)
            return conf - 0.001 * dist
        best = max(valid, key=_score)

    box = boxes[best]
    center = (0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3]))
    return box, center


def _crop_with_margin(
    frame: np.ndarray,
    box: np.ndarray,
    margin_ratio: float = config.FACE_MARGIN_RATIO,
    out_size: int = config.FACE_IMAGE_SIZE,
) -> np.ndarray:
    """Crop square region around face box with proportional margin and resize."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh) * (1.0 + 2.0 * margin_ratio)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    nx1 = max(0, int(round(cx - side / 2.0)))
    ny1 = max(0, int(round(cy - side / 2.0)))
    nx2 = min(w_img, int(round(cx + side / 2.0)))
    ny2 = min(h_img, int(round(cy + side / 2.0)))

    crop = frame[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        crop = frame
    pil_crop = Image.fromarray(crop.astype(np.uint8))
    resized = pil_crop.resize((out_size, out_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def detect_faces(
    frames: list[np.ndarray],
    mtcnn: MTCNN,
    frame_indices: list[int] | None = None,
    label: str = "",
) -> tuple[list[np.ndarray], list[int], list[list[float]]]:
    """
    Detect and crop the primary face from each frame.

    Returns
    -------
    face_crops    : list of (299, 299, 3) uint8 RGB numpy arrays
    valid_indices : original frame indices where a face was detected
    face_boxes    : [x1, y1, x2, y2] boxes in original frame coordinates
    """
    if frame_indices is None:
        frame_indices = list(range(len(frames)))

    face_crops: list[np.ndarray] = []
    valid_indices: list[int] = []
    face_boxes: list[list[float]] = []
    prev_center: tuple[float, float] | None = None

    for frame, orig_idx in zip(frames, frame_indices):
        pil = Image.fromarray(frame.astype(np.uint8))
        boxes, probs = mtcnn.detect(pil)
        if boxes is None or len(boxes) == 0:
            continue
        box, prev_center = _select_face_box(boxes, probs, prev_center)
        crop = _crop_with_margin(frame, box)
        face_crops.append(crop)
        valid_indices.append(int(orig_idx))
        face_boxes.append([float(v) for v in box])

    tag = f" [{label}]" if label else ""
    print(f"[FaceDetector]{tag} Detected faces in {len(face_crops)}/{len(frames)} frames")
    return face_crops, valid_indices, face_boxes
