# metrics_report.py
# Aggregates detection, faithfulness, and attribution metrics into JSON and visual dashboards.

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from . import config


def aggregate_metrics(
    label: str,
    inference_results: dict,
    faithfulness_results: dict,
    stability_results: dict,
    sparsity_results: dict,
) -> dict:
    fake_scores = inference_results["fake_scores"]
    return {
        "label": label,
        "predicted_verdict": inference_results["video_pred_name"],
        "n_frames": int(len(fake_scores)),
        "mean_fake_prob": float(np.mean(fake_scores)),
        "std_fake_prob": float(np.std(fake_scores)),
        "verdict_consistency": float(stability_results["verdict_consistency"]),
        "mean_dauc": float(faithfulness_results["mean_dauc"]),
        "mean_iauc": float(faithfulness_results["mean_iauc"]),
        "top20_saliency_concentration": float(faithfulness_results["mean_top20_concentration"]),
        "mean_sparsity": float(sparsity_results["mean_sparsity"]),
        "top_k_coverage": float(sparsity_results["top_k_coverage"]),
    }


def print_summary(summary: dict) -> None:
    line = "-" * 56
    print(f"\n{line}")
    print(f"  Summary — {summary['label'].upper()}  (Verdict: {summary['predicted_verdict']})")
    print(line)
    print(f"  Frames analyzed      : {summary['n_frames']}")
    print(f"  Mean P(fake)         : {summary['mean_fake_prob']:.4f} +/- {summary['std_fake_prob']:.4f}")
    print(f"  Verdict consistency  : {summary['verdict_consistency']*100:.1f}%")
    print(f"  GradCAM++ DAUC (low) : {summary['mean_dauc']:.4f}")
    print(f"  GradCAM++ IAUC (high): {summary['mean_iauc']:.4f}")
    print(f"  SHAP Sparsity (Gini) : {summary['mean_sparsity']:.4f}")
    print(f"  SHAP Top-{int(config.SPARSITY_TOP_K*100)}% cov.    : {summary['top_k_coverage']*100:.1f}%")
    print(line)


def save_single_report(summary: dict, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"generated_at": datetime.now().isoformat(), "result": summary}
    path = out / "metrics_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Report] JSON -> {path}")
    return path


def save_combined_report(
    real_summary: dict,
    fake_summary: dict,
    output_dir: str | Path,
    real_inference: dict,
    fake_inference: dict,
) -> Path:
    """Save paired metrics JSON and visual comparison dashboard."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    report = {
        "generated_at": datetime.now().isoformat(),
        "threshold": config.CLASSIFICATION_THRESHOLD,
        "real": real_summary,
        "fake": fake_summary,
    }
    json_path = out / "metrics_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Report] JSON -> {json_path}")

    C_REAL = "#1D9E75"
    C_FAKE = "#D85A30"

    fig = plt.figure(figsize=(17, 13), facecolor="#0f0f0f")
    fig.suptitle(
        "Explainable Deepfake Detection — Pair Comparison Report",
        fontsize=15, color="white", fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(
        3, 3, figure=fig, hspace=0.52, wspace=0.32,
        top=0.92, bottom=0.07, left=0.07, right=0.97,
    )

    def style(ax, title: str) -> None:
        ax.set_title(title, color="white", fontsize=10, pad=10)
        ax.tick_params(colors="gray", labelsize=8)
        ax.spines[:].set_color("#333")
        ax.set_facecolor("#1a1a1a")

    # 1. Radar chart of XAI faithfulness & concentration metrics
    ax_rad = fig.add_subplot(gs[0, 0], polar=True)
    metric_names = ["1-DAUC", "IAUC", "Sparsity", "Top-K", "Consistency"]
    real_raw = [
        1.0 - real_summary["mean_dauc"],
        real_summary["mean_iauc"],
        real_summary["mean_sparsity"],
        real_summary["top_k_coverage"],
        real_summary["verdict_consistency"],
    ]
    fake_raw = [
        1.0 - fake_summary["mean_dauc"],
        fake_summary["mean_iauc"],
        fake_summary["mean_sparsity"],
        fake_summary["top_k_coverage"],
        fake_summary["verdict_consistency"],
    ]
    angs = np.linspace(0, 2 * np.pi, len(metric_names), endpoint=False).tolist()
    angs += angs[:1]
    real_plot = real_raw + real_raw[:1]
    fake_plot = fake_raw + fake_raw[:1]
    ax_rad.plot(angs, real_plot, color=C_REAL, linewidth=2, label="Real input")
    ax_rad.fill(angs, real_plot, alpha=0.15, color=C_REAL)
    ax_rad.plot(angs, fake_plot, color=C_FAKE, linewidth=2, label="Fake input")
    ax_rad.fill(angs, fake_plot, alpha=0.15, color=C_FAKE)
    ax_rad.set_xticks(angs[:-1])
    ax_rad.set_xticklabels(metric_names, fontsize=8, color="white")
    ax_rad.set_ylim(0, 1)
    ax_rad.tick_params(colors="gray", labelsize=6.5)
    ax_rad.spines["polar"].set_color("#333")
    ax_rad.set_facecolor("#1a1a1a")
    ax_rad.set_title("XAI Quality Profile", color="white", fontsize=10, pad=18)
    ax_rad.legend(fontsize=7.5, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333", loc="upper right", bbox_to_anchor=(1.32, 1.15))

    # 2. GradCAM++ Faithfulness (DAUC vs IAUC)
    ax_faith = fig.add_subplot(gs[0, 1])
    xx = np.array([0, 1])
    w = 0.32
    dauc_v = [real_summary["mean_dauc"], fake_summary["mean_dauc"]]
    iauc_v = [real_summary["mean_iauc"], fake_summary["mean_iauc"]]
    b1 = ax_faith.bar(xx - w / 2, dauc_v, width=w, color="#E24B4A", label="DAUC (lower better)")
    b2 = ax_faith.bar(xx + w / 2, iauc_v, width=w, color="#1D9E75", label="IAUC (higher better)")
    for b, v in list(zip(b1, dauc_v)) + list(zip(b2, iauc_v)):
        ax_faith.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color="white")
    ax_faith.set_xticks(xx)
    ax_faith.set_xticklabels(["Real input", "Fake input"], color="gray")
    ax_faith.set_ylim(0, 1.32)
    ax_faith.set_ylabel("AUC", color="#aaa", fontsize=8)
    style(ax_faith, "GradCAM++ Faithfulness (Predicted Class)")
    ax_faith.legend(fontsize=7.5, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333", loc="upper right")

    # 3. Mean P(fake) comparison
    ax_prob = fig.add_subplot(gs[0, 2])
    pvals = [real_summary["mean_fake_prob"], fake_summary["mean_fake_prob"]]
    perrs = [real_summary["std_fake_prob"], fake_summary["std_fake_prob"]]
    pbars = ax_prob.bar(["Real input", "Fake input"], pvals, yerr=perrs, capsize=4, color=[C_REAL, C_FAKE], width=0.42, error_kw={"ecolor": "#aaa"})
    ax_prob.axhline(config.CLASSIFICATION_THRESHOLD, color="white", linestyle="--", linewidth=0.9, alpha=0.6, label=f"Threshold {config.CLASSIFICATION_THRESHOLD:.2f}")
    for b, v in zip(pbars, pvals):
        ax_prob.text(b.get_x() + b.get_width() / 2, min(v + 0.04, 1.07), f"{v:.3f}", ha="center", fontsize=8.5, color="white")
    ax_prob.set_ylim(0, 1.18)
    ax_prob.set_ylabel("Mean P(fake)", color="#aaa", fontsize=8)
    style(ax_prob, "Detection Score Separation")
    ax_prob.legend(fontsize=7.5, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333")

    # 4. Frame-level confidence curves
    ax_conf = fig.add_subplot(gs[1, :2])
    r_sc = real_inference["fake_scores"]
    f_sc = fake_inference["fake_scores"]
    ax_conf.plot(np.arange(len(r_sc)), r_sc, color=C_REAL, linewidth=2, marker="o", markersize=4, label=f"Real input ({real_summary['predicted_verdict']})")
    ax_conf.plot(np.arange(len(f_sc)), f_sc, color=C_FAKE, linewidth=2, marker="s", markersize=4, label=f"Fake input ({fake_summary['predicted_verdict']})")
    ax_conf.axhline(config.CLASSIFICATION_THRESHOLD, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_conf.set_ylim(0, 1.05)
    ax_conf.set_xlabel("Sampled frame index", color="#aaa", fontsize=8)
    ax_conf.set_ylabel("P(fake)", color="#aaa", fontsize=8)
    style(ax_conf, "Frame-level P(fake) — Real vs Fake")
    ax_conf.legend(fontsize=8.5, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333")

    # 5. SHAP Sparsity comparison
    ax_sp = fig.add_subplot(gs[1, 2])
    sp_vals = [real_summary["mean_sparsity"], fake_summary["mean_sparsity"]]
    tk_vals = [real_summary["top_k_coverage"], fake_summary["top_k_coverage"]]
    s1 = ax_sp.bar(xx - w / 2, sp_vals, width=w, color=[C_REAL, C_FAKE], alpha=0.9, label="Gini sparsity")
    s2 = ax_sp.bar(xx + w / 2, tk_vals, width=w, color=[C_REAL, C_FAKE], alpha=0.45, hatch="//", label=f"Top-{int(config.SPARSITY_TOP_K*100)}% cov.")
    for b, v in list(zip(s1, sp_vals)) + list(zip(s2, tk_vals)):
        ax_sp.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color="white")
    ax_sp.set_xticks(xx)
    ax_sp.set_xticklabels(["Real input", "Fake input"], color="gray")
    ax_sp.set_ylim(0, 1.2)
    ax_sp.set_ylabel("Score", color="#aaa", fontsize=8)
    style(ax_sp, "SHAP Attribution Concentration")
    ax_sp.legend(fontsize=7.5, labelcolor="white", facecolor="#1a1a1a", edgecolor="#333")

    # 6. Summary scorecard (descriptive, no invalid real-vs-fake "winner")
    ax_sc = fig.add_subplot(gs[2, :])
    ax_sc.axis("off")
    headers = ["Metric", "Module", "Real Input", "Fake Input", "Interpretation"]
    rows = [
        ["Predicted Verdict", "XceptionNet", real_summary["predicted_verdict"], fake_summary["predicted_verdict"], f"Threshold = {config.CLASSIFICATION_THRESHOLD:.2f} on mean P(fake)"],
        ["Mean P(fake)", "XceptionNet", f"{real_summary['mean_fake_prob']:.3f}", f"{fake_summary['mean_fake_prob']:.3f}", "Near 0 = Real, Near 1 = Fake"],
        ["DAUC (lower better)", "GradCAM++", f"{real_summary['mean_dauc']:.3f}", f"{fake_summary['mean_dauc']:.3f}", "Blurred-baseline deletion AUC on predicted class"],
        ["IAUC (higher better)", "GradCAM++", f"{real_summary['mean_iauc']:.3f}", f"{fake_summary['mean_iauc']:.3f}", "Blurred-baseline insertion AUC on predicted class"],
        ["Sparsity (Gini)", "PartitionSHAP", f"{real_summary['mean_sparsity']:.3f}", f"{fake_summary['mean_sparsity']:.3f}", f"Top {int(config.SPARSITY_TOP_K*100)}% pixels carry {real_summary['top_k_coverage']*100:.1f}% (R) / {fake_summary['top_k_coverage']*100:.1f}% (F) of |SHAP|"],
    ]

    col_x = [0.01, 0.21, 0.36, 0.49, 0.62]
    header_y = 0.90
    row_h = 0.145
    for j, h in enumerate(headers):
        ax_sc.text(col_x[j], header_y, h, transform=ax_sc.transAxes, fontsize=9, color="#aaa", fontweight="bold")
    ax_sc.axhline(0.84, color="#333", linewidth=0.8, xmin=0.01, xmax=0.99)

    for ri, row in enumerate(rows):
        y = header_y - (ri + 1) * row_h
        for j, cell in enumerate(row):
            color = C_REAL if j == 2 else (C_FAKE if j == 3 else "white")
            ax_sc.text(col_x[j], y, cell, transform=ax_sc.transAxes, fontsize=8.5, color=color, va="center")

    png_path = out / "metrics_comparison.png"
    fig.savefig(png_path, dpi=130, facecolor="#0f0f0f", bbox_inches="tight")
    plt.close(fig)
    print(f"[Report] Comparison dashboard -> {png_path}")
    return png_path
