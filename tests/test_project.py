from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from tomato_disease.calibration import choose_confidence_threshold
from tomato_disease.data import ImageRecord, discover_dataset, split_records
from tomato_disease.image_quality import assess_image_quality
from tomato_disease.image_utils import project_heatmap_to_original, square_pad_with_geometry
from tomato_disease.inference import predict_with_heatmap
from tomato_disease.metrics import calculate_metrics, macro_accuracy
from tomato_disease.models import build_model
from tomato_disease.robustness import SYNTHETIC_SCENES, apply_corruption
from tomato_disease.selective import meets_minimum_accuracy, should_abstain
from tomato_disease.train import add_sensor_noise, create_optimizer
from tests.oracle import EXPECTED_UNIFORM_CENTER


class DatasetTests(unittest.TestCase):
    def test_discovery_uses_class_folders_and_rejects_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = (
                "00000000-0000-0000-0000-000000000001",
                "00000000-0000-0000-0000-000000000002",
            )
            for index, class_name in enumerate(("Tomato___healthy", "Tomato___Early_blight")):
                class_dir = root / class_name
                class_dir.mkdir()
                Image.new("RGB", (16, 16)).save(class_dir / f"{ids[index]}___1.jpg")
            names, records = discover_dataset(root)
            self.assertEqual(names, ["Tomato___Early_blight", "Tomato___healthy"])
            self.assertEqual(len(records), 2)

            duplicate = root / "Tomato___healthy" / f"{ids[0]}___copy.jpg"
            Image.new("RGB", (16, 16)).save(duplicate)
            with self.assertRaisesRegex(ValueError, "Duplicate image ID"):
                discover_dataset(root)

    def test_split_is_deterministic_and_disjoint(self) -> None:
        records = [
            ImageRecord(Path(f"{label}-{index}.jpg"), label, f"{label}-{index}")
            for label in range(2)
            for index in range(100)
        ]
        first = split_records(records, seed=7)
        second = split_records(records, seed=7)
        self.assertEqual(
            [[item.image_id for item in split] for split in first],
            [[item.image_id for item in split] for split in second],
        )
        id_sets = [{item.image_id for item in split} for split in first]
        self.assertFalse(id_sets[0] & id_sets[1])
        self.assertFalse(id_sets[0] & id_sets[2])
        self.assertFalse(id_sets[1] & id_sets[2])
        self.assertEqual([len(split) for split in first], [160, 20, 20])


class ImagePipelineTests(unittest.TestCase):
    def test_letterbox_preserves_geometry_and_heatmap_projection(self) -> None:
        image = Image.new("RGB", (200, 100), (100, 100, 100))
        padded, geometry = square_pad_with_geometry(image, size=224)
        _left, top, width, height = geometry
        self.assertEqual(padded.size, (224, 224))
        self.assertEqual((width, height), (224, 112))
        self.assertEqual(top, 56)
        heatmap = Image.new("L", (224, 224), 200)
        projected = project_heatmap_to_original(heatmap, image.size, geometry)
        self.assertEqual(projected.size, image.size)
        self.assertEqual(projected.getpixel((100, 50)), 200)

    def test_synthetic_scene_fixtures_match_independent_oracle(self) -> None:
        original = Image.new("RGB", (120, 120), (100, 100, 100))
        for scene in SYNTHETIC_SCENES:
            with self.subTest(scene=scene):
                result = apply_corruption(original, scene)
                self.assertEqual(result.size, original.size)
                if scene in EXPECTED_UNIFORM_CENTER:
                    self.assertEqual(result.getpixel((60, 60)), EXPECTED_UNIFORM_CENTER[scene])
        noisy_a = apply_corruption(original, "noise")
        noisy_b = apply_corruption(original, "noise")
        self.assertEqual(noisy_a.tobytes(), noisy_b.tobytes())

    def test_quality_gate_flags_blank_and_accepts_detailed_sample(self) -> None:
        blank = Image.new("RGB", (256, 256), (0, 0, 0))
        accepted, reasons = assess_image_quality(blank)
        self.assertFalse(accepted)
        self.assertTrue(reasons)
        detailed = Image.new("RGB", (256, 256), (0, 0, 0))
        for y in range(0, 256, 16):
            for x in range(0, 256, 16):
                if (x + y) // 16 % 2:
                    detailed.paste((255, 255, 255), (x, y, x + 16, y + 16))
        self.assertTrue(assess_image_quality(detailed)[0])

    def test_classifier_returns_probabilities_and_original_size_heatmap(self) -> None:
        image = Image.new("RGB", (192, 128), (80, 140, 50))
        image.getexif()[274] = 6
        for architecture in ("mobilenet_v3_small", "efficientnet_b0"):
            with self.subTest(architecture=architecture):
                model = build_model(architecture, 3)
                probabilities, heatmap = predict_with_heatmap(model, image)
                self.assertEqual(probabilities.shape, (3,))
                self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
                self.assertEqual(heatmap.size, (128, 192))
                calibrated, _ = predict_with_heatmap(model, image, temperature=2.0)
                self.assertFalse(torch.allclose(probabilities, calibrated))
                with self.assertRaisesRegex(ValueError, "temperature must be positive"):
                    predict_with_heatmap(model, image, temperature=0)


class SelectivePredictionTests(unittest.TestCase):
    def test_calibrated_threshold_does_not_fall_below_confidence_floor(self) -> None:
        confidence = torch.tensor([0.6, 0.8, 0.95])
        logits = torch.stack((torch.logit(confidence), torch.logit(1 - confidence)), dim=1)
        threshold = choose_confidence_threshold(
            logits,
            labels=torch.zeros(3, dtype=torch.long),
            temperature=1.0,
            target_error=0.0,
            minimum_selected=1,
            fallback=0.9,
        )
        self.assertGreaterEqual(threshold, 0.9)

    def test_accuracy_gate_requires_threshold_and_available_metric(self) -> None:
        self.assertTrue(meets_minimum_accuracy(0.85, 0.85))
        self.assertTrue(meets_minimum_accuracy(0.9, 0.85))
        self.assertFalse(meets_minimum_accuracy(0.849, 0.85))
        self.assertFalse(meets_minimum_accuracy(None, 0.85))

    def test_macro_accuracy_weights_each_present_class_equally(self) -> None:
        self.assertAlmostEqual(macro_accuracy([0, 0, 0, 1], [0, 0, 1, 1], 2), 5 / 6)

    def test_abstains_for_quality_low_confidence_and_small_margin(self) -> None:
        probabilities = torch.tensor([0.85, 0.10, 0.05])
        self.assertTrue(should_abstain(probabilities, False, 0.75, 0.08)[0])
        self.assertTrue(should_abstain(torch.tensor([0.5, 0.3, 0.2]), True, 0.75, 0.08)[0])
        self.assertTrue(should_abstain(torch.tensor([0.7, 0.68, 0.02]), True, 0.6, 0.08)[0])
        self.assertFalse(should_abstain(probabilities, True, 0.75, 0.08)[0])

    def test_selective_metrics_count_critical_accepted_errors(self) -> None:
        metrics = calculate_metrics(
            labels=[0, 0, 1, 1],
            predictions=[0, 1, 1, 0],
            abstained=[False, False, True, False],
            expected_abstain=[False, False, True, True],
            critical_scene=[False, True, True, True],
        )
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.coverage, 0.75)
        self.assertAlmostEqual(metrics.abstention_correctness or 0, 0.75)
        self.assertAlmostEqual(metrics.critical_scene_failure_rate or 0, 2 / 3)

    def test_metrics_reject_mismatched_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal non-zero lengths"):
            calculate_metrics([0], [0, 1], [False])


class TrainingTests(unittest.TestCase):
    def test_sensor_noise_is_reproducible_and_clamped(self) -> None:
        image = torch.zeros((3, 16, 16))
        torch.manual_seed(7)
        first = add_sensor_noise(image)
        torch.manual_seed(7)
        second = add_sensor_noise(image)
        self.assertTrue(torch.equal(first, second))
        self.assertGreater(float(first.max()), 0.0)
        self.assertGreaterEqual(float(first.min()), 0.0)
        self.assertLessEqual(float(first.max()), 1.0)

    def test_pretrained_optimizer_uses_lower_backbone_learning_rate(self) -> None:
        model = build_model("mobilenet_v3_small", 3)
        optimizer = create_optimizer(model, learning_rate=1e-4, pretrained=True)
        self.assertEqual(len(optimizer.param_groups), 2)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-4)
        self.assertEqual(optimizer.param_groups[1]["lr"], 1e-3)

    def test_scratch_optimizer_uses_one_learning_rate(self) -> None:
        model = build_model("mobilenet_v3_small", 3)
        optimizer = create_optimizer(model, learning_rate=1e-3, pretrained=False)
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-3)


if __name__ == "__main__":
    unittest.main()
