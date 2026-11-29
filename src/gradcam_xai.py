# gradcam_xai.py
# Explainability Module A — GradCAM++ saliency + Deletion/Insertion Faithfulness (DAUC / IAUC)

from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

try:
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
except ImportError as exc:
    raise ImportError("Install grad-cam: pip install grad-cam") from exc

from . import config


def _norm(arr: np.ndarray) -> np.ndarray:
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def _blur_baseline_tensor(face_tensor: torch.Tensor) -> torch.Tensor:
    """Build a Gaussian-blurred baseline tensor (avoids harsh zero-fill edge artifacts)."""
    k = config.BLUR_KERNEL_SIZE
    blurred_list = []
    for i in range(face_tensor.shape[0]):
        arr = face_tensor[i].permute(1, 2, 0).cpu().numpy()
        blurred = cv2.GaussianBlur(arr, (k, k), config.BLUR_SIGMA)
        blurred_list.append(torch.from_numpy(blurred).permute(2, 0, 1))
    return torch.stack(blurred_list, dim=0)


class GradCAMExplainer:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module, device: str = config.DEVICE):
        self.model = model
        self.device = device
        self.cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])

    def explain(
        self,
        face_tensor: torch.Tensor,
        target_classes: list[int] | np.ndarray | int | None = None,
    ) -> np.ndarray:
        """
        Compute GradCAM++ saliency maps (N, H, W) in [0, 1].
        If `target_classes` is None, explains each frame's predicted class.
        """
        n = face_tensor.shape[0]
        if target_classes is None:
            self.model.eval()
            with torch.no_grad():
                preds = []
                for s in range(0, n, config.BATCH_SIZE):
                    logits = self.model(face_tensor[s:s + config.BATCH_SIZE].to(self.device))
                    preds.extend(logits.argmax(dim=-1).cpu().tolist())
            class_list = preds
        elif isinstance(target_classes, int):
            class_list = [target_classes] * n
        else:
            class_list = [int(c) for c in target_classes]

        maps = []
        bs = config.BATCH_SIZE
        iterator = range(0, n, bs)
        if n > bs:
            iterator = tqdm(iterator, desc="GradCAM++ saliency", unit="batch")

        for s in iterator:
            batch = face_tensor[s:s + bs].to(self.device)
            targets = [ClassifierOutputTarget(c) for c in class_list[s:s + bs]]
            maps.append(self.cam(input_tensor=batch, targets=targets))

        return np.concatenate(maps, axis=0)


def compute_faithfulness(
    model: torch.nn.Module,
    face_tensor: torch.Tensor,
    saliency_maps: np.ndarray,
    target_classes: list[int] | np.ndarray | int | None = None,
    device: str = config.DEVICE,
    steps: int = config.FAITHFULNESS_STEPS,
) -> dict:
    """
    Compute Deletion AUC (DAUC, lower=more faithful) and Insertion AUC (IAUC, higher=more faithful)
    with a Gaussian-blurred baseline on each frame's target/predicted class probability.
    """
    n = face_tensor.shape[0]
    model.eval()

    if target_classes is None:
        with torch.no_grad():
            probs_init = torch.softmax(model(face_tensor.to(device)), dim=-1).cpu()
            class_list = probs_init.argmax(dim=-1).tolist()
    elif isinstance(target_classes, int):
        class_list = [target_classes] * n
    else:
        class_list = [int(c) for c in target_classes]

    blurred_all = _blur_baseline_tensor(face_tensor)
    percentiles = np.linspace(0.0, 1.0, steps + 1)
    del_curves = np.zeros((n, steps + 1), dtype=np.float32)
    ins_curves = np.zeros((n, steps + 1), dtype=np.float32)
    top20_energy = []

    iterator = range(n)
    if n > 1:
        iterator = tqdm(iterator, desc="Faithfulness (DAUC/IAUC)", unit="frame")

    for fi in iterator:
        orig = face_tensor[fi:fi + 1].clone()
        blur = blurred_all[fi:fi + 1].clone()
        cls = class_list[fi]

        sal = _norm(saliency_maps[fi])
        flat_sal = sal.flatten()
        sorted_idx = np.argsort(flat_sal)[::-1]
        k20 = max(1, int(0.20 * len(flat_sal)))
        top20_energy.append(float(flat_sal[sorted_idx[:k20]].sum() / (flat_sal.sum() + 1e-8)))

        del_batch = []
        ins_batch = []
        for pct in percentiles:
            n_pix = int(pct * len(flat_sal))
            d_img = orig.clone()
            i_img = blur.clone()
            if n_pix > 0:
                rows, cols = np.unravel_index(sorted_idx[:n_pix], sal.shape)
                d_img[0, :, rows, cols] = blur[0, :, rows, cols]
                i_img[0, :, rows, cols] = orig[0, :, rows, cols]
            del_batch.append(d_img)
            ins_batch.append(i_img)

        del_tensor = torch.cat(del_batch, dim=0)
        ins_tensor = torch.cat(ins_batch, dim=0)
        with torch.no_grad():
            del_probs = []
            ins_probs = []
            for s in range(0, del_tensor.shape[0], config.BATCH_SIZE):
                dp = torch.softmax(model(del_tensor[s:s + config.BATCH_SIZE].to(device)), dim=-1)[:, cls]
                ip = torch.softmax(model(ins_tensor[s:s + config.BATCH_SIZE].to(device)), dim=-1)[:, cls]
                del_probs.extend(dp.cpu().tolist())
                ins_probs.extend(ip.cpu().tolist())
        del_curves[fi] = np.array(del_probs, dtype=np.float32)
        ins_curves[fi] = np.array(ins_probs, dtype=np.float32)

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    dauc_per = trapz_fn(del_curves, x=percentiles, axis=1)
    iauc_per = trapz_fn(ins_curves, x=percentiles, axis=1)

    return {
        "deletion_curves": del_curves,
        "insertion_curves": ins_curves,
        "dauc_per_frame": dauc_per,
        "iauc_per_frame": iauc_per,
        "mean_dauc": float(np.mean(dauc_per)),
        "mean_iauc": float(np.mean(iauc_per)),
        "mean_top20_concentration": float(np.mean(top20_energy)),
        "target_classes": class_list,
    }


def make_gradcam_overlay(face_rgb: np.ndarray, saliency_map: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Blend a single RGB face crop (299x299x3) with a GradCAM++ heatmap."""
    hm = _norm(saliency_map)
    if hm.shape != face_rgb.shape[:2]:
        hm = cv2.resize(hm, (face_rgb.shape[1], face_rgb.shape[0]))
    hm_rgb = (cm.jet(hm)[:, :, :3] * 255).astype(np.uint8)
    return cv2.addWeighted(face_rgb.astype(np.uint8), 1.0 - alpha, hm_rgb, alpha, 0)


def save_gradcam_dashboard(
    face_crops: list[np.ndarray],
    saliency_maps: np.ndarray,
    faithfulness: dict,
    fake_scores: np.ndarray,
    output_dir: str | Path,
    label: str,
    frame_indices: list[int] | None = None,
) -> Path:
    """Save GradCAM++ dashboard PNG showing crops, heatmaps, overlays, and DAUC/IAUC curves."""
    out = Path(output_dir) / "gradcam" / label
    out.mkdir(parents=True, exist_ok=True)

    n = min(len(face_crops), config.VIS_MAX_FRAMES)
    if frame_indices is None:
        frame_indices = list(range(len(face_crops)))

    fig = plt.figure(figsize=(max(12, n * 2.4), 16), facecolor="#0f0f0f")
    fig.suptitle(
        f"GradCAM++ Explainability Dashboard — {label.upper()}",
        fontsize=15, color="white", fontweight="bold", y=0.98,
    )

    cols = max(n, 2)
    gs = gridspec.GridSpec(
        4, cols, figure=fig, hspace=0.42, wspace=0.14,
        top=0.93, bottom=0.06, left=0.06, right=0.96,
    )

    for i in range(n):
        verdict = "FAKE" if fake_scores[i] >= config.CLASSIFICATION_THRESHOLD else "REAL"
        vc = "#D85A30" if verdict == "FAKE" else "#1D9E75"

        ax0 = fig.add_subplot(gs[0, i])
        ax0.imshow(face_crops[i].astype(np.uint8))
        ax0.set_title(f"Frame {frame_indices[i]}", fontsize=8.5, color="white")
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_visible(False)
        ax0.set_xlabel(f"{verdict}  P(fake)={fake_scores[i]:.2f}", fontsize=7.5, color=vc, labelpad=3)

        ax1 = fig.add_subplot(gs[1, i])
        hm = _norm(saliency_maps[i])
        ax1.imshow(hm, cmap="jet", vmin=0, vmax=1)
        tcls = faithfulness["target_classes"][i]
        ax1.set_title(f"GradCAM++ ({'FAKE' if tcls == 1 else 'REAL'})", fontsize=8, color="white")
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[2, i])
        ax2.imshow(make_gradcam_overlay(face_crops[i], saliency_maps[i]))
        ax2.set_title("Overlay", fontsize=8, color="white")
        ax2.axis("off")

    d_curves = faithfulness["deletion_curves"]
    x_pct = np.linspace(0, 100, d_curves.shape[1])
    half = cols // 2

    ax_del = fig.add_subplot(gs[3, :half])
    d_mean = d_curves.mean(axis=0)
    for ci in range(min(d_curves.shape[0], n)):
        ax_del.plot(x_pct, d_curves[ci], color="#E24B4A", alpha=0.2, linewidth=0.9)
    ax_del.plot(x_pct, d_mean, color="#E24B4A", linewidth=2.4, label=f"Mean DAUC = {faithfulness['mean_dauc']:.3f}")
    ax_del.set_title("Deletion Curve (steep drop = faithful)", color="white", fontsize=9.5)
    ax_del.set_xlabel("% salient pixels blurred", color="#aaa", fontsize=8)
    ax_del.set_ylabel("P(predicted class)", color="#aaa", fontsize=8)
    ax_del.set_ylim(0, 1.05)
    ax_del.tick_params(colors="gray", labelsize=7.5)
    ax_del.spines[:].set_color("#333")
    ax_del.set_facecolor("#1a1a1a")
    ax_del.legend(fontsize=8, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333")

    ax_ins = fig.add_subplot(gs[3, half:])
    i_curves = faithfulness["insertion_curves"]
    i_mean = i_curves.mean(axis=0)
    for ci in range(min(i_curves.shape[0], n)):
        ax_ins.plot(x_pct, i_curves[ci], color="#1D9E75", alpha=0.2, linewidth=0.9)
    ax_ins.plot(x_pct, i_mean, color="#1D9E75", linewidth=2.4, label=f"Mean IAUC = {faithfulness['mean_iauc']:.3f}")
    ax_ins.set_title("Insertion Curve (steep rise = faithful)", color="white", fontsize=9.5)
    ax_ins.set_xlabel("% salient pixels revealed", color="#aaa", fontsize=8)
    ax_ins.set_ylabel("P(predicted class)", color="#aaa", fontsize=8)
    ax_ins.set_ylim(0, 1.05)
    ax_ins.tick_params(colors="gray", labelsize=7.5)
    ax_ins.spines[:].set_color("#333")
    ax_ins.set_facecolor("#1a1a1a")
    ax_ins.legend(fontsize=8, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333")

    path = out / "gradcam_dashboard.png"
    fig.savefig(path, dpi=130, facecolor="#0f0f0f", bbox_inches="tight")
    plt.close(fig)
    print(f"[GradCAM++] Dashboard saved -> {path}")
    return path
