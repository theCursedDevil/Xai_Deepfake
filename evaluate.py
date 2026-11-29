# evaluate.py
# Dataset-level evaluation for images/videos with leakage detection and sklearn metrics.
# Usage:
#   python evaluate.py --data-dir path/to/dataset   # expects real/ and fake/ subfolders
#   python evaluate.py --manifest path/to/manifest.csv  # columns: path,label[,video_id,identity_id,split]

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from src import config
from src.frame_extractor import is_image_file, is_video_file, load_media
from src.face_detector import build_mtcnn, detect_faces
from src.xception_model import build_xception, preprocess_faces, run_inference


def check_dataset_leakage(df: pd.DataFrame) -> list[str]:
    """Check for video_id or identity_id overlap across splits in a manifest."""
    warnings: list[str] = []
    if "split" not in df.columns:
        return warnings

    for col in ("video_id", "identity_id"):
        if col not in df.columns:
            continue
        clean = df.dropna(subset=[col, "split"])
        split_map = clean.groupby(col)["split"].nunique()
        leaked = split_map[split_map > 1].index.tolist()
        if leaked:
            warnings.append(
                f"Data leakage detected: {len(leaked)} '{col}' entries appear in multiple splits "
                f"(examples: {leaked[:5]})"
            )
    return warnings


def load_dataset_entries(data_dir: str | None = None, manifest_csv: str | None = None) -> pd.DataFrame:
    """Load dataset items with ground-truth binary label (0=real, 1=fake)."""
    if manifest_csv:
        df = pd.read_csv(manifest_csv)
        if "path" not in df.columns or "label" not in df.columns:
            raise ValueError("Manifest CSV must contain 'path' and 'label' columns.")
        df["label"] = df["label"].map(lambda v: 1 if str(v).strip().lower() in {"1", "fake", "deepfake"} else 0)
        return df

    if not data_dir:
        raise ValueError("Provide either --data-dir or --manifest.")

    root = Path(data_dir)
    rows = []
    for label_name, label_val in [("real", 0), ("fake", 1)]:
        sub = root / label_name
        if not sub.is_dir():
            raise FileNotFoundError(f"Expected subfolder '{sub}' in dataset directory.")
        for p in sorted(sub.rglob("*")):
            if p.is_file() and (is_image_file(p) or is_video_file(p)):
                rows.append({"path": str(p), "label": label_val})
    if not rows:
        raise ValueError(f"No supported image/video files found under {root}")
    return pd.DataFrame(rows)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = config.CLASSIFICATION_THRESHOLD,
) -> dict:
    """Compute standard academic classification metrics from ground-truth and predicted P(fake)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics = {
        "n_samples": int(len(y_true)),
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def save_evaluation_plots(y_true: np.ndarray, y_prob: np.ndarray, metrics: dict, out_dir: Path) -> Path:
    """Generate Confusion Matrix, ROC curve, PR curve, and score histogram."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    cm = np.array(metrics["confusion_matrix"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor="#0f0f0f")
    fig.suptitle("Model Evaluation Report", fontsize=14, color="white", fontweight="bold")

    # 1. Confusion Matrix
    ax = axes[0, 0]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred Real", "Pred Fake"], color="white")
    ax.set_yticks([0, 1], labels=["True Real", "True Fake"], color="white")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14, fontweight="bold")
    ax.set_title(f"Confusion Matrix (Acc={metrics['accuracy']*100:.1f}%, F1={metrics['f1_score']:.3f})", color="white", fontsize=10)

    # 2. ROC Curve
    ax = axes[0, 1]
    ax.set_facecolor("#1a1a1a")
    if metrics["roc_auc"] is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, color="#1D9E75", linewidth=2, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_title("ROC Curve", color="white", fontsize=10)
    ax.set_xlabel("False Positive Rate", color="#aaa")
    ax.set_ylabel("True Positive Rate", color="#aaa")
    ax.tick_params(colors="gray")
    ax.legend(facecolor="#1a1a1a", labelcolor="white")

    # 3. PR Curve
    ax = axes[1, 0]
    ax.set_facecolor("#1a1a1a")
    if metrics["pr_auc"] is not None:
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ax.plot(rec, prec, color="#378ADD", linewidth=2, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    ax.set_title("Precision-Recall Curve", color="white", fontsize=10)
    ax.set_xlabel("Recall", color="#aaa")
    ax.set_ylabel("Precision", color="#aaa")
    ax.tick_params(colors="gray")
    ax.legend(facecolor="#1a1a1a", labelcolor="white")

    # 4. Score Histogram
    ax = axes[1, 1]
    ax.set_facecolor("#1a1a1a")
    ax.hist(y_prob[y_true == 0], bins=15, alpha=0.65, color="#1D9E75", label="True Real")
    ax.hist(y_prob[y_true == 1], bins=15, alpha=0.65, color="#D85A30", label="True Fake")
    ax.axvline(metrics["threshold"], color="white", linestyle="--", linewidth=1, label=f"Threshold {metrics['threshold']:.2f}")
    ax.set_title("Predicted P(fake) Distribution", color="white", fontsize=10)
    ax.set_xlabel("P(fake)", color="#aaa")
    ax.set_ylabel("Count", color="#aaa")
    ax.tick_params(colors="gray")
    ax.legend(facecolor="#1a1a1a", labelcolor="white")

    out_path = out_dir / "evaluation_dashboard.png"
    fig.savefig(out_path, dpi=130, facecolor="#0f0f0f", bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_dataset(
    data_dir: str | None = None,
    manifest_csv: str | None = None,
    out_dir: str | Path = Path(config.OUTPUT_DIR) / "eval",
    device: str = "auto",
    max_frames: int = config.MAX_FRAMES,
    threshold: float = config.CLASSIFICATION_THRESHOLD,
) -> dict:
    resolved_device = config.get_device(device)
    df = load_dataset_entries(data_dir=data_dir, manifest_csv=manifest_csv)
    leakage_warnings = check_dataset_leakage(df)
    for w in leakage_warnings:
        print(f"[WARNING] {w}")

    model = build_xception(weights_path=config.XCEPTION_WEIGHTS, device=resolved_device)
    mtcnn = build_mtcnn(device=resolved_device)

    y_true, y_prob, per_item = [], [], []
    skipped = 0
    for row in df.itertuples(index=False):
        try:
            frames, indices, _ = load_media(row.path, max_frames=max_frames)
            crops, _, _ = detect_faces(frames, mtcnn, frame_indices=indices)
            if not crops:
                skipped += 1
                continue
            tensor = preprocess_faces(crops)
            inf = run_inference(model, tensor, device=resolved_device, threshold=threshold)
            y_true.append(int(row.label))
            y_prob.append(float(inf["video_fake_prob"]))
            per_item.append({
                "path": row.path,
                "true_label": int(row.label),
                "pred_prob": float(inf["video_fake_prob"]),
                "pred_label": int(inf["video_pred_label"]),
                "n_faces": len(crops),
            })
        except Exception as exc:
            print(f"[Eval] Skipped {row.path}: {exc}")
            skipped += 1

    if not y_true:
        raise RuntimeError("No valid samples with detected faces could be evaluated.")

    metrics = compute_classification_metrics(np.array(y_true), np.array(y_prob), threshold=threshold)
    metrics["skipped_samples"] = skipped
    metrics["leakage_warnings"] = leakage_warnings

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "samples": per_item}, f, indent=2)
    plot_path = save_evaluation_plots(np.array(y_true), np.array(y_prob), metrics, out_path)
    print(f"[Eval] Acc={metrics['accuracy']:.4f} | F1={metrics['f1_score']:.4f} | ROC-AUC={metrics['roc_auc']}")
    print(f"[Eval] Saved report -> {out_path / 'evaluation_report.json'} and {plot_path}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate Deepfake Detector on a labeled dataset")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with real/ and fake/ subfolders")
    parser.add_argument("--manifest", type=str, default=None, help="CSV with path,label[,video_id,identity_id,split]")
    parser.add_argument("--out", type=str, default=str(Path(config.OUTPUT_DIR) / "eval"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-frames", type=int, default=config.MAX_FRAMES)
    parser.add_argument("--threshold", type=float, default=config.CLASSIFICATION_THRESHOLD)
    args = parser.parse_args()
    evaluate_dataset(args.data_dir, args.manifest, args.out, args.device, args.max_frames, args.threshold)


if __name__ == "__main__":
    main()
