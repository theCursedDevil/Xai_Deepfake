# shap_xai.py
# Explainability Module B — 299x299 PartitionSHAP + Sparsity + Frame Confidence Stability

from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

try:
    import shap
except ImportError as exc:
    raise ImportError("Install shap: pip install shap") from exc

from . import config


def _make_predict_fn(model: nn.Module, device: str):
    """SHAP-compatible predict function taking uint8/float RGB arrays (B, 299, 299, 3)."""
    norm = transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    model.eval()

    def predict_fn(images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        # (B, H, W, 3) -> (B, 3, H, W)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        tensor = norm(tensor)
        probs = []
        with torch.no_grad():
            for s in range(0, tensor.shape[0], config.BATCH_SIZE):
                batch = tensor[s:s + config.BATCH_SIZE].to(device)
                p = torch.softmax(model(batch), dim=-1).cpu().numpy()
                probs.append(p)
        return np.concatenate(probs, axis=0)

    return predict_fn


def compute_shap_values(
    model: nn.Module,
    face_crops: list[np.ndarray],
    device: str = config.DEVICE,
    label: str = "",
    max_frames: int = config.SHAP_MAX_FRAMES,
    max_evals: int = config.SHAP_MAX_EVALS,
) -> tuple[np.ndarray, list[int]]:
    """
    Compute full-resolution (299x299) SHAP attributions via PartitionExplainer
    with a hierarchical blur masker (avoids downsampling/OOD black-pixel artifacts).

    Returns
    -------
    shap_fake : np.ndarray of shape (K, 299, 299, 3) for the FAKE class (index 1).
    explained_positions : list of indices into `face_crops` that were explained.
    """
    total = len(face_crops)
    if total == 0:
        raise ValueError("face_crops cannot be empty")

    if total <= max_frames:
        explained_positions = list(range(total))
    else:
        explained_positions = np.unique(
            np.linspace(0, total - 1, num=max_frames, dtype=int)
        ).tolist()

    imgs = np.stack([face_crops[i].astype(np.uint8) for i in explained_positions], axis=0)
    predict_fn = _make_predict_fn(model, device)
    masker = shap.maskers.Image(config.SHAP_BLUR_KERNEL, imgs[0].shape)
    explainer = shap.PartitionExplainer(predict_fn, masker, output_names=["Real", "Fake"])

    tag = f" [{label}]" if label else ""
    print(f"[SHAP]{tag} Explaining {len(imgs)}/{total} frames at 299x299 (max_evals={max_evals})")

    explanation = explainer(imgs, max_evals=max_evals, batch_size=config.BATCH_SIZE, silent=True)
    vals = np.asarray(explanation.values, dtype=np.float32)
    # PartitionExplainer returns (K, H, W, C, 2) for binary softmax outputs
    shap_fake = vals[..., 1] if vals.ndim == 5 else vals
    return shap_fake, explained_positions


def compute_sparsity(shap_values: np.ndarray) -> dict:
    """
    Compute spatial Gini sparsity and Top-K pixel attribution concentration
    over the 299x299 spatial |SHAP| maps (summed across RGB channels).
    """
    spatial_abs = np.abs(shap_values).sum(axis=-1)  # (K, H, W)
    n_pixels = spatial_abs.shape[1] * spatial_abs.shape[2]
    k = max(1, int(n_pixels * config.SPARSITY_TOP_K))

    sparsity: list[float] = []
    top_k_cov: list[float] = []

    for frame_map in spatial_abs:
        flat = frame_map.flatten()
        total = float(flat.sum())
        if total <= 1e-12:
            sparsity.append(0.0)
            top_k_cov.append(0.0)
            continue

        sorted_v = np.sort(flat)
        idx = np.arange(1, n_pixels + 1, dtype=np.float64)
        gini = float((2.0 * np.sum(idx * sorted_v)) / (n_pixels * total) - (n_pixels + 1.0) / n_pixels)
        sparsity.append(float(np.clip(gini, 0.0, 1.0)))

        top_sum = float(sorted_v[-k:].sum())
        top_k_cov.append(float(top_sum / total))

    return {
        "per_frame_sparsity": sparsity,
        "mean_sparsity": float(np.mean(sparsity)),
        "top_k_coverage": float(np.mean(top_k_cov)),
    }


def compute_temporal_stability(
    fake_scores: np.ndarray,
    frame_indices: list[int] | None = None,
    threshold: float = config.CLASSIFICATION_THRESHOLD,
) -> dict:
    """
    Summarize frame-level confidence consistency across sampled frames.
    (XceptionNet is frame-independent, so this measures prediction stability rather than temporal memory.)
    """
    scores = np.asarray(fake_scores, dtype=np.float32)
    mean_p = float(np.mean(scores))
    video_is_fake = mean_p >= threshold
    agree = ((scores >= threshold) == video_is_fake).mean() if len(scores) > 0 else 1.0

    return {
        "mean_prob": mean_p,
        "std_prob": float(np.std(scores)),
        "min_prob": float(np.min(scores)),
        "max_prob": float(np.max(scores)),
        "prob_range": float(np.max(scores) - np.min(scores)),
        "temporal_variance": float(np.var(scores)),
        "verdict_consistency": float(agree),
        "n_frames": int(len(scores)),
        "frame_indices": frame_indices if frame_indices is not None else list(range(len(scores))),
    }


def make_shap_overlay(face_rgb: np.ndarray, shap_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Create (signed_overlay_rgb, abs_magnitude_heatmap_rgb) for a single frame.
    Red highlights push toward FAKE; blue highlights push toward REAL.
    """
    signed = shap_frame.sum(axis=-1)  # (H, W)
    vmax = float(np.percentile(np.abs(signed), 99)) + 1e-8
    norm_signed = np.clip(signed / vmax, -1.0, 1.0)

    # Diverging RGB map on top of grayscale face for intuitive inspection
    gray = cv2.cvtColor(face_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    base = np.stack([gray, gray, gray], axis=-1) * 0.45

    pos = np.clip(norm_signed, 0.0, 1.0)
    neg = np.clip(-norm_signed, 0.0, 1.0)
    overlay = base.copy()
    overlay[..., 0] = np.clip(overlay[..., 0] + pos * 0.85, 0.0, 1.0)
    overlay[..., 1] = np.clip(overlay[..., 1] + (pos + neg) * 0.10, 0.0, 1.0)
    overlay[..., 2] = np.clip(overlay[..., 2] + neg * 0.85, 0.0, 1.0)

    abs_map = np.abs(shap_frame).sum(axis=-1)
    abs_norm = (abs_map - abs_map.min()) / (abs_map.max() - abs_map.min() + 1e-8)
    return (overlay * 255).astype(np.uint8), abs_norm


def save_shap_dashboard(
    face_crops: list[np.ndarray],
    shap_values: np.ndarray,
    explained_positions: list[int],
    stability: dict,
    sparsity: dict,
    output_dir: str | Path,
    label: str,
    fake_scores: np.ndarray,
    frame_indices: list[int] | None = None,
) -> Path:
    """Save full-resolution SHAP dashboard PNG."""
    out = Path(output_dir) / "shap" / label
    out.mkdir(parents=True, exist_ok=True)

    if frame_indices is None:
        frame_indices = list(range(len(face_crops)))

    n = len(explained_positions)
    cols = max(n, 2)
    fig = plt.figure(figsize=(max(12, cols * 2.5), 16), facecolor="#0f0f0f")
    fig.suptitle(
        f"SHAP (299x299 PartitionExplainer) Dashboard — {label.upper()}",
        fontsize=15, color="white", fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(
        4, cols, figure=fig, hspace=0.45, wspace=0.14,
        top=0.93, bottom=0.06, left=0.06, right=0.96,
    )

    for i, pos in enumerate(explained_positions):
        sc = float(fake_scores[pos])
        verdict = "FAKE" if sc >= config.CLASSIFICATION_THRESHOLD else "REAL"
        vc = "#D85A30" if verdict == "FAKE" else "#1D9E75"

        ax0 = fig.add_subplot(gs[0, i])
        ax0.imshow(face_crops[pos].astype(np.uint8))
        ax0.set_title(f"Frame {frame_indices[pos]}", fontsize=8.5, color="white")
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_visible(False)
        ax0.set_xlabel(f"{verdict}  P(fake)={sc:.2f}", fontsize=7.5, color=vc, labelpad=3)

        signed_img, abs_map = make_shap_overlay(face_crops[pos], shap_values[i])

        ax1 = fig.add_subplot(gs[1, i])
        ax1.imshow(signed_img)
        ax1.set_title("Signed SHAP (Red=Fake, Blue=Real)", fontsize=7.5, color="white")
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[2, i])
        ax2.imshow(abs_map, cmap="inferno", vmin=0, vmax=1)
        ax2.set_title(f"|SHAP| Gini={sparsity['per_frame_sparsity'][i]:.2f}", fontsize=8, color="white")
        ax2.axis("off")

    half = cols // 2

    ax_conf = fig.add_subplot(gs[3, :half])
    xs = np.arange(len(fake_scores))
    ax_conf.plot(xs, fake_scores, color="#378ADD", linewidth=2.2, marker="o", markersize=4, label="P(fake)")
    ax_conf.axhline(config.CLASSIFICATION_THRESHOLD, color="gray", linestyle="--", linewidth=0.9, label="Threshold 0.5")
    ax_conf.set_ylim(0, 1.05)
    ax_conf.set_title(
        f"Frame Confidence Stability (std={stability['std_prob']:.3f}, agree={stability['verdict_consistency']*100:.0f}%)",
        color="white", fontsize=9.5,
    )
    ax_conf.set_xlabel("Sampled frame index", color="#aaa", fontsize=8)
    ax_conf.set_ylabel("P(fake)", color="#aaa", fontsize=8)
    ax_conf.tick_params(colors="gray", labelsize=7.5)
    ax_conf.spines[:].set_color("#333")
    ax_conf.set_facecolor("#1a1a1a")
    ax_conf.legend(fontsize=8, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333")

    ax_gauge = fig.add_subplot(gs[3, half:])
    cov = sparsity["top_k_coverage"]
    k_pc = config.SPARSITY_TOP_K * 100
    cats = [f"Top {k_pc:.0f}% pixels", f"Remaining {100-k_pc:.0f}%"]
    vals = [cov, 1.0 - cov]
    bars = ax_gauge.barh(cats, vals, color=["#D85A30", "#333333"], height=0.45)
    for bar, v in zip(bars, vals):
        ax_gauge.text(v + 0.02, bar.get_y() + bar.get_height() / 2, f"{v*100:.1f}%", va="center", color="white", fontsize=9, fontweight="bold")
    ax_gauge.set_xlim(0, 1.2)
    ax_gauge.set_title(
        f"Spatial Attribution Concentration (Mean Gini={sparsity['mean_sparsity']:.3f})",
        color="white", fontsize=9.5,
    )
    ax_gauge.set_xlabel("Fraction of total |SHAP|", color="#aaa", fontsize=8)
    ax_gauge.tick_params(colors="gray", labelsize=7.5)
    ax_gauge.spines[:].set_color("#333")
    ax_gauge.set_facecolor("#1a1a1a")

    path = out / "shap_dashboard.png"
    fig.savefig(path, dpi=130, facecolor="#0f0f0f", bbox_inches="tight")
    plt.close(fig)
    print(f"[SHAP] Dashboard saved -> {path}")
    return path
