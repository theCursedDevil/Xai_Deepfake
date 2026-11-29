# frame_extractor.py
# Uniform video frame sampling and single-image loading with validation.

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from . import config


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in config.SUPPORTED_IMAGE_EXTS


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in config.SUPPORTED_VIDEO_EXTS


def load_image(image_path: str | Path) -> tuple[list[np.ndarray], list[int], dict]:
    """Load a single image as a 1-element RGB frame list."""
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    try:
        with Image.open(p) as img:
            rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Could not decode image '{p.name}': {exc}") from exc

    meta = {"media_type": "image", "total_frames": 1, "fps": 0.0, "sampled_indices": [0]}
    return [rgb], [0], meta


def extract_frames(
    video_path: str | Path,
    label: str = "",
    max_frames: int = config.MAX_FRAMES,
) -> tuple[list[np.ndarray], list[int], dict]:
    """
    Uniformly sample up to `max_frames` RGB frames across the entire video.

    Returns (frames, frame_indices, metadata).
    """
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {p}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"Could not open video stream: {p.name}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

        frames: list[np.ndarray] = []
        sampled_indices: list[int] = []

        if total_frames > 0:
            n_target = min(max_frames, total_frames)
            target_ids = np.unique(np.linspace(0, total_frames - 1, num=n_target, dtype=int))
            for idx in target_ids.tolist():
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    sampled_indices.append(int(idx))

        # Sequential fallback if seeking/frame-count metadata failed on container
        if not frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_frames: list[tuple[int, np.ndarray]] = []
            fid = 0
            while cap.isOpened():
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                all_frames.append((fid, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                fid += 1
            if all_frames:
                pick = np.unique(np.linspace(0, len(all_frames) - 1, num=min(max_frames, len(all_frames)), dtype=int))
                for pi in pick.tolist():
                    sampled_indices.append(all_frames[pi][0])
                    frames.append(all_frames[pi][1])
                total_frames = len(all_frames)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No readable frames found in video: {p.name}")

    tag = f" [{label}]" if label else ""
    print(f"[FrameExtractor]{tag} {len(frames)}/{total_frames} frames sampled @ {fps:.1f} fps")
    meta = {
        "media_type": "video",
        "total_frames": int(total_frames),
        "fps": fps,
        "sampled_indices": sampled_indices,
    }
    return frames, sampled_indices, meta


def load_media(
    media_path: str | Path,
    label: str = "",
    max_frames: int = config.MAX_FRAMES,
) -> tuple[list[np.ndarray], list[int], dict]:
    """Load either an image or a video into RGB frames + frame indices."""
    p = Path(media_path)
    if is_image_file(p):
        return load_image(p)
    if is_video_file(p):
        return extract_frames(p, label=label, max_frames=max_frames)
    raise ValueError(
        f"Unsupported media format '{p.suffix}'. "
        f"Supported images: {sorted(config.SUPPORTED_IMAGE_EXTS)}, "
        f"videos: {sorted(config.SUPPORTED_VIDEO_EXTS)}"
    )
