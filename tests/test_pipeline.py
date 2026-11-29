import sys
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
import evaluate
from src import face_detector
from src import frame_extractor
from src import gradcam_xai
from src import metrics_report
from src import shap_xai
from src import xception_model


class TestXceptionAndConfig(unittest.TestCase):
    def test_strict_checkpoint_load_and_inference(self):
        model = xception_model.build_xception(config.XCEPTION_WEIGHTS, device="cpu")
        tl = xception_model.get_target_layer(model)
        self.assertIsInstance(tl, torch.nn.Module)

        crops = [np.random.randint(0, 255, (299, 299, 3), dtype=np.uint8) for _ in range(2)]
        tensor = xception_model.preprocess_faces(crops)
        self.assertEqual(tuple(tensor.shape), (2, 3, 299, 299))

        res = xception_model.run_inference(model, tensor, device="cpu", label="unit")
        self.assertEqual(res["probs"].shape, (2, 2))
        np.testing.assert_allclose(res["probs"].sum(axis=1), np.ones(2), atol=1e-5)
        self.assertIn(res["video_pred_name"], ("REAL", "FAKE"))

    def test_invalid_checkpoint_raises(self):
        with self.assertRaises(FileNotFoundError):
            xception_model.build_xception("does_not_exist.pth", device="cpu")


class TestMediaAndFaceDetection(unittest.TestCase):
    def test_load_image_and_unsupported_ext(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "test.png"
            cv2.imwrite(str(img_path), np.zeros((120, 120, 3), dtype=np.uint8))
            frames, indices, meta = frame_extractor.load_media(img_path)
            self.assertEqual(len(frames), 1)
            self.assertEqual(indices, [0])
            self.assertEqual(meta["media_type"], "image")

            bad_path = Path(tmp) / "bad.txt"
            bad_path.write_text("hello")
            with self.assertRaises(ValueError):
                frame_extractor.load_media(bad_path)

    def test_uniform_video_sampling_and_corrupt_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "sample.mp4"
            writer = cv2.VideoWriter(
                str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 128)
            )
            for i in range(20):
                frame = np.full((128, 128, 3), i * 10, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            frames, indices, meta = frame_extractor.extract_frames(vid_path, max_frames=5)
            self.assertEqual(len(frames), 5)
            self.assertEqual(indices[0], 0)
            self.assertEqual(indices[-1], 19)
            self.assertEqual(meta["media_type"], "video")

            corrupt = Path(tmp) / "corrupt.mp4"
            corrupt.write_bytes(b"not a valid video")
            with self.assertRaises(ValueError):
                frame_extractor.extract_frames(corrupt)

    def test_crop_with_margin_shape(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        crop = face_detector._crop_with_margin(frame, np.array([100, 100, 220, 240]))
        self.assertEqual(crop.shape, (299, 299, 3))


class TestExplainabilityAndDashboards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = xception_model.build_xception(config.XCEPTION_WEIGHTS, device="cpu")
        cls.tl = xception_model.get_target_layer(cls.model)

    def test_gradcam_faithfulness_and_single_frame_dashboard(self):
        crop = np.random.randint(0, 255, (299, 299, 3), dtype=np.uint8)
        tensor = xception_model.preprocess_faces([crop])
        inf = xception_model.run_inference(self.model, tensor, device="cpu")

        cam = gradcam_xai.GradCAMExplainer(self.model, self.tl, device="cpu")
        sal = cam.explain(tensor, target_classes=inf["pred_labels"])
        self.assertEqual(sal.shape, (1, 299, 299))
        self.assertGreater(float(sal.max()), 0.0)

        faith = gradcam_xai.compute_faithfulness(
            self.model, tensor, sal, target_classes=inf["pred_labels"], device="cpu", steps=5
        )
        self.assertTrue(0.0 <= faith["mean_dauc"] <= 1.0)
        self.assertTrue(0.0 <= faith["mean_iauc"] <= 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = gradcam_xai.save_gradcam_dashboard(
                [crop], sal, faith, inf["fake_scores"], tmp, "unit", frame_indices=[0]
            )
            self.assertTrue(out_png.is_file())

    def test_partition_shap_and_sparsity(self):
        crop = np.random.randint(0, 255, (299, 299, 3), dtype=np.uint8)
        shap_vals, pos = shap_xai.compute_shap_values(
            self.model, [crop], device="cpu", label="unit", max_frames=1, max_evals=50
        )
        self.assertEqual(shap_vals.shape, (1, 299, 299, 3))
        self.assertEqual(pos, [0])

        sp = shap_xai.compute_sparsity(shap_vals)
        self.assertTrue(0.0 <= sp["mean_sparsity"] <= 1.0)
        self.assertTrue(0.0 <= sp["top_k_coverage"] <= 1.0)

        stab = shap_xai.compute_temporal_stability(np.array([0.8]), [0])
        with tempfile.TemporaryDirectory() as tmp:
            out_png = shap_xai.save_shap_dashboard(
                [crop], shap_vals, pos, stab, sp, tmp, "unit", np.array([0.8]), frame_indices=[0]
            )
            self.assertTrue(out_png.is_file())


class TestEvaluationAndLeakage(unittest.TestCase):
    def test_classification_metrics_and_leakage_detection(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.4, 0.7, 0.9])
        m = evaluate.compute_classification_metrics(y_true, y_prob)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["f1_score"], 1.0)
        self.assertAlmostEqual(m["roc_auc"], 1.0)

        df = pd.DataFrame([
            {"path": "a.mp4", "label": 0, "video_id": "v1", "identity_id": "id1", "split": "train"},
            {"path": "b.mp4", "label": 1, "video_id": "v2", "identity_id": "id1", "split": "test"},
        ])
        warnings = evaluate.check_dataset_leakage(df)
        self.assertEqual(len(warnings), 1)
        self.assertIn("identity_id", warnings[0])

        with tempfile.TemporaryDirectory() as tmp:
            plot_path = evaluate.save_evaluation_plots(y_true, y_prob, m, Path(tmp))
            self.assertTrue(plot_path.is_file())


if __name__ == "__main__":
    unittest.main()
