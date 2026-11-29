# main.py — Explainable Deepfake Detection Pipeline (Single Image/Video or Real/Fake Pair)
# Examples:
#   python main.py --input sample.mp4
#   python main.py --input face.jpg
#   python main.py --real real.mp4 --fake fake.mp4

from __future__ import annotations

import argparse
from pathlib import Path
import random
import numpy as np
import torch

from src import config
from src.frame_extractor import load_media
from src.face_detector import build_mtcnn, detect_faces
from src.xception_model import build_xception, preprocess_faces, run_inference, get_target_layer
from src.gradcam_xai import GradCAMExplainer, compute_faithfulness, save_gradcam_dashboard
from src.shap_xai import compute_shap_values, compute_sparsity, compute_temporal_stability, save_shap_dashboard
from src.metrics_report import aggregate_metrics, print_summary, save_combined_report, save_single_report


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def analyze_media(
    media_path: str | Path,
    label: str,
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    mtcnn,
    device: str,
    output_dir: str | Path,
    max_frames: int = config.MAX_FRAMES,
    shap_evals: int = config.SHAP_MAX_EVALS,
    save_dashboards: bool = True,
) -> dict:
    """
    Run full detection + GradCAM++ + PartitionSHAP pipeline for one image or video.
    Returns a structured dict containing summary, inference, crops, and XAI outputs.
    """
    frames, sampled_indices, meta = load_media(media_path, label=label, max_frames=max_frames)
    face_crops, valid_indices, face_boxes = detect_faces(
        frames, mtcnn, frame_indices=sampled_indices, label=label
    )
    if not face_crops:
        raise RuntimeError(f"No faces detected in '{media_path}'.")

    face_tensor = preprocess_faces(face_crops)
    inference_results = run_inference(model, face_tensor, device=device, label=label)
    print(
        f"[Inference] [{label}] Verdict={inference_results['video_pred_name']} | "
        f"mean P(fake)={inference_results['video_fake_prob']:.4f}"
    )

    # GradCAM++ on each frame's predicted class + Gaussian-blurred DAUC/IAUC
    explainer = GradCAMExplainer(model, target_layer, device=device)
    saliency_maps = explainer.explain(face_tensor, target_classes=inference_results["pred_labels"])
    faithfulness = compute_faithfulness(
        model, face_tensor, saliency_maps, target_classes=inference_results["pred_labels"], device=device
    )

    # 299x299 PartitionSHAP + Sparsity + Confidence Stability
    shap_vals, explained_positions = compute_shap_values(
        model, face_crops, device=device, label=label, max_evals=shap_evals
    )
    sparsity = compute_sparsity(shap_vals)
    stability = compute_temporal_stability(inference_results["fake_scores"], valid_indices)

    gradcam_path = None
    shap_path = None
    if save_dashboards:
        gradcam_path = save_gradcam_dashboard(
            face_crops, saliency_maps, faithfulness,
            inference_results["fake_scores"], output_dir, label, frame_indices=valid_indices,
        )
        shap_path = save_shap_dashboard(
            face_crops, shap_vals, explained_positions, stability, sparsity,
            output_dir, label, inference_results["fake_scores"], frame_indices=valid_indices,
        )

    summary = aggregate_metrics(label, inference_results, faithfulness, stability, sparsity)
    print_summary(summary)

    return {
        "summary": summary,
        "meta": meta,
        "inference": inference_results,
        "face_crops": face_crops,
        "valid_indices": valid_indices,
        "face_boxes": face_boxes,
        "saliency_maps": saliency_maps,
        "faithfulness": faithfulness,
        "shap_values": shap_vals,
        "explained_positions": explained_positions,
        "sparsity": sparsity,
        "stability": stability,
        "gradcam_dashboard": str(gradcam_path) if gradcam_path else None,
        "shap_dashboard": str(shap_path) if shap_path else None,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Explainable Deepfake Detection Pipeline")
    parser.add_argument("--input", type=str, default=None, help="Path to a single image or video")
    parser.add_argument("--real", type=str, default=None, help="Path to real image/video (paired mode)")
    parser.add_argument("--fake", type=str, default=None, help="Path to fake image/video (paired mode)")
    parser.add_argument("--out", type=str, default=config.OUTPUT_DIR, help="Output directory")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-frames", type=int, default=config.MAX_FRAMES)
    parser.add_argument("--shap-evals", type=int, default=config.SHAP_MAX_EVALS)
    return parser.parse_args()


def main():
    set_seed()
    args = parse_args()

    if not args.input and not (args.real and args.fake):
        raise SystemExit("Provide either --input <file> OR both --real <file> and --fake <file>.")

    device = config.get_device(args.device)
    print(f"[Main] Using device: {device} (MTCNN on {config.get_mtcnn_device(device)})")
    Path(args.out).mkdir(parents=True, exist_ok=True)

    model = build_xception(weights_path=config.XCEPTION_WEIGHTS, device=device)
    target_layer = get_target_layer(model)
    mtcnn = build_mtcnn(device=device)

    if args.input:
        res = analyze_media(
            args.input, "sample", model, target_layer, mtcnn, device, args.out,
            max_frames=args.max_frames, shap_evals=args.shap_evals,
        )
        save_single_report(res["summary"], args.out)
    else:
        real_res = analyze_media(
            args.real, "real", model, target_layer, mtcnn, device, args.out,
            max_frames=args.max_frames, shap_evals=args.shap_evals,
        )
        fake_res = analyze_media(
            args.fake, "fake", model, target_layer, mtcnn, device, args.out,
            max_frames=args.max_frames, shap_evals=args.shap_evals,
        )
        save_combined_report(
            real_res["summary"], fake_res["summary"], args.out,
            real_res["inference"], fake_res["inference"],
        )

    print(f"\n[Main] Done. Outputs saved in: {args.out}/")


if __name__ == "__main__":
    main()
