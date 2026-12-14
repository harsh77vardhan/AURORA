import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from aurora.quality import QualityConfig, assess_image
from aurora.quality.detector.data import EyeDetectionDataset, prepare_image
from aurora.quality.detector.inference import LearnedEyeDetector, save_checkpoint
from aurora.quality.detector.model import DetectorConfig, EyeLocalizationModel
from aurora.quality.detector.training import TrainingConfig, detector_loss, evaluate, fit


class EyeDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        thread_count = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, thread_count)
        torch.set_num_threads(1)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "annotations.jsonl"
        self.model_config = DetectorConfig(image_size=96)

    def fixture(self, name, split, eye="yes", box=None, modality="smartphone_external_eye"):
        file = self.root / f"{name}.png"
        width, height = (128, 64)
        image = Image.new("RGB", (width, height), (80, 90, 105))
        draw = ImageDraw.Draw(image)
        # Fixture labels come from the shape recipe rather than from a photograph.
        draw.rectangle((4, 4, 12 + len(name), 14), fill=(145, 160, 180))
        if box:
            draw.ellipse((box[0], box[1], box[2] - 1, box[3] - 1), fill=(220, 200, 190))
        image.save(file)
        return {
            "schema_version": 1,
            "image_id": file.name,
            "source_id": f"synthetic-{split}",
            "source_url": "urn:aurora:phase-6.2:synthetic-smoke",
            "license_id": "aurora-test-fixture",
            "sha256": sha256(file.read_bytes()).hexdigest(),
            "patient_group": name,
            "duplicate_group": None,
            "parent_image_id": None,
            "synthetic": True,
            "synthetic_method": "pillow-geometric-shapes-v1",
            "capture_modality": modality,
            "device_group": None,
            "width": width,
            "height": height,
            "eye_present": eye,
            "eye_bbox_xyxy": box,
            "visibility": "unknown",
            "quality_grade": "unknown",
            "blur_type": "unknown",
            "exposure_issue": "unknown",
            "glare": "unknown",
            "obstruction": "unknown",
            "partial_crop": "unknown",
            "eye_closed": "unknown",
            "eligibility": "uncertain",
            "eligibility_task": "single_external_eye_v1",
            "annotation_method": "synthetic_recipe",
            "annotation_guideline_version": "phase-6.2-smoke-v1",
            "reviewer_role": "none",
            "reviewer_agreement": "unknown",
            "split": split,
        }

    def write_manifest(self, *rows):
        self.manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
        )

    def dataset(self, split):
        return EyeDetectionDataset(
            self.manifest, self.root, split=split, image_size=self.model_config.image_size,
        )

    def test_letterbox_remaps_to_original_half_open_box(self):
        image = Image.new("RGB", (128, 64), (220, 150, 80))
        tensor, geometry = prepare_image(image, 96)
        self.assertEqual(tensor.shape, (3, 96, 96))
        self.assertEqual(geometry.to_original_box((0.25, 0.375, 0.75, 0.625)), (32, 16, 96, 48))

    def test_detector_loader_checks_exif_oriented_dimensions_and_box(self):
        record = self.fixture("oriented", "train", box=[16, 32, 48, 96])
        path = self.root / record["image_id"]
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (128, 64), (222, 125, 60)).save(path, exif=exif)
        record["sha256"] = sha256(path.read_bytes()).hexdigest()
        record["width"], record["height"] = 64, 128
        self.write_manifest(record)
        with Image.open(path) as image:
            tensor, geometry = prepare_image(image, self.model_config.image_size)
        sample = self.dataset("train")[0]
        torch.testing.assert_close(sample["image"], tensor)
        self.assertEqual(geometry.to_original_box(sample["bbox"]), (16, 32, 48, 96))

    def test_fixture_loader_preserves_presence_and_target_distinctions(self):
        positive = self.fixture("positive", "train", box=[32, 16, 96, 48])
        negative = self.fixture("negative-noeye", "train", "no", modality="non_eye_photo")
        full_face = self.fixture("multiple-targets", "train", modality="full_face")
        unknown = self.fixture("unknown-crop", "train", "unknown")
        self.write_manifest(positive, negative, full_face, unknown)
        samples = list(self.dataset("train"))
        boxed, = [sample for sample in samples if sample["box_known"].item()]
        torch.testing.assert_close(boxed["bbox"], torch.tensor([0.25, 0.375, 0.75, 0.625]))
        self.assertCountEqual(
            (
                (sample["eye_present"].item(), sample["localizable"].item(),
                 sample["box_known"].item())
                for sample in samples
            ),
            [(1, 1, True), (0, 0, False), (1, 0, False), (-1, -1, False)],
        )

    def test_manifest_rejects_patient_overlap(self):
        train = self.fixture("positive-train", "train", box=[32, 16, 96, 48])
        validation = self.fixture("other-positive-validation", "validation", box=[24, 12, 88, 46])
        validation["patient_group"] = train["patient_group"]
        self.write_manifest(train, validation)
        with self.assertRaises(ValueError):
            self.dataset("train")

    def test_manifest_rejects_duplicate_hash_and_derivative_overlap(self):
        for key in ("duplicate_group", "sha256", "parent_image_id"):
            with self.subTest(key=key):
                train = self.fixture("parent-train", "train", box=[32, 16, 96, 48])
                val = self.fixture("separate-val", "validation", box=[24, 12, 88, 46])
                if key == "duplicate_group":
                    train[key] = val[key] = "same-family"
                elif key == "sha256":
                    val[key] = train[key]
                else:
                    val[key] = train["image_id"]
                self.write_manifest(train, val)
                with self.assertRaises(ValueError):
                    self.dataset("train")

    def test_hard_negative_annotations_exclude_known_eyes(self):
        eye = self.fixture("eyes", "train", box=[32, 16, 96, 48])
        negative = self.fixture("circular-object", "train", "no", modality="non_eye_photo")
        self.write_manifest(eye, negative)
        with self.assertRaisesRegex(ValueError, "known non-eye"):
            EyeDetectionDataset(
                self.manifest, self.root, split="train", hard_negative_ids=[eye["image_id"]],
            )
        dataset = EyeDetectionDataset(
            self.manifest, self.root, split="train", hard_negative_ids=[negative["image_id"]],
        )
        self.assertEqual(dataset[1]["hard_negative"].item(), 1)
        self.assertEqual(dataset[0]["hard_negative"].item(), 0)

    def test_dataset_rejects_unverified_image_bytes(self):
        record = self.fixture("positive", "train", box=[32, 16, 96, 48])
        record["sha256"] = "0" * 64
        self.write_manifest(record)
        with self.assertRaises(ValueError):
            self.dataset("train")[0]

    def test_model_forward_and_bounded_synthetic_optimization(self):
        self.write_manifest(
            self.fixture("training-positive", "train", box=[32, 16, 96, 48]),
            self.fixture("training-neg", "train", "no", modality="non_eye_photo"),
            self.fixture("validation-eye", "validation", box=[28, 12, 92, 46]),
            self.fixture("validation-negative", "validation", "no", modality="non_eye_photo"),
        )
        training = DataLoader(self.dataset("train"), batch_size=2)
        validation = DataLoader(self.dataset("validation"), batch_size=2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(62)
            model = EyeLocalizationModel(self.model_config)
            model.eval()
            before = [parameter.detach().clone() for parameter in model.parameters()]
            with torch.inference_mode():
                output = model(next(iter(training))["image"])
            self.assertEqual(output["presence_logits"].shape, (2,))
            self.assertEqual(output["localization_logits"].shape, (2,))
            self.assertEqual(output["boxes"].shape, (2, 4))
            self.assertTrue(torch.isfinite(output["boxes"]).all())
            self.assertTrue((output["boxes"] >= 0).all() and (output["boxes"] <= 1).all())
            self.assertTrue((output["boxes"][:, 2:] > output["boxes"][:, :2]).all())
            checkpoint_candidates = []
            history = fit(
                model, training, validation,
                config=TrainingConfig(epochs=1, max_train_batches=1, max_validation_batches=1),
                on_best=lambda candidate, _: checkpoint_candidates.append(candidate.training),
            )
            self.assertEqual(checkpoint_candidates, [False])
            self.assertTrue(any(
                not torch.equal(original, trained)
                for original, trained in zip(before, model.parameters(), strict=True)
            ))
            metrics = evaluate(model, validation, config=self.model_config)
            self.assertEqual(metrics["samples"], 2)
            self.assertEqual(metrics["reference_box_count"], 1)
            self.assertEqual(history[0]["train_batches"], 1)
            validation_report = history[0]["validation"].copy()
            self.assertGreater(validation_report.pop("validation_loss"), 0)
            self.assertEqual(validation_report, metrics)

    def test_loss_masks_unknown_labels_and_boxes(self):
        presence = torch.tensor([0.0, 5.0], requires_grad=True)
        localizable = torch.tensor([0.0, -5.0], requires_grad=True)
        boxes = torch.tensor([[0.1, 0.1, 0.7, 0.7], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
        outputs = {"presence_logits": presence, "localization_logits": localizable, "boxes": boxes}
        batch = {
            "eye_present": torch.tensor([1.0, -1.0]),
            "localizable": torch.tensor([1.0, -1.0]),
            "box_known": torch.tensor([True, False]),
            "bbox": torch.tensor([[0.2, 0.2, 0.6, 0.6], [0.0, 0.0, 0.0, 0.0]]),
        }
        loss = detector_loss(outputs, batch)
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertNotEqual(presence.grad[0].item(), 0)
        self.assertNotEqual(localizable.grad[0].item(), 0)
        self.assertGreater(boxes.grad[0].abs().sum().item(), 0)
        self.assertEqual(presence.grad[1].item(), 0)
        self.assertEqual(localizable.grad[1].item(), 0)
        torch.testing.assert_close(boxes.grad[1], torch.zeros(4))

    def test_evaluation_tracks_abstention_localization_and_strata(self):
        target = [0.25, 0.25, 0.75, 0.75]
        half = [0.25, 0.25, 0.50, 0.75]
        model = torch.nn.Linear(1, 1, bias=False)
        predictions = {
            "presence_logits": torch.tensor([10, 10, -10, 10, -10, 10, 10], dtype=torch.float32),
            "localization_logits": torch.tensor([10, -10, -10, 10, 10, 10, 10], dtype=torch.float32),
            "boxes": torch.tensor([target, target, target, target, target, [0.25, 0, 0.75, 0.1], half]),
        }
        model.forward = lambda images: predictions
        batch = {
            "image": torch.zeros(7, 3, 96, 96),
            "eye_present": torch.tensor([1, 1, 0, 0, -1, 1, 1]),
            "box_known": torch.tensor([True, True, False, False, False, True, True]),
            "bbox": torch.tensor([target, target, [0.0] * 4, [0.0] * 4, [0.0] * 4, target, target]),
            "content_bounds": torch.tensor([[0.0, 0.25, 1.0, 0.75]] * 7),
            "source_id": ["a", "a", "b", "b", "b", "a", "a"],
            "image_id": [f"fixture-{i}" for i in range(7)],
            "localizable": torch.tensor([1, 0, 0, 0, -1, 1, 1]),
            "full_face": torch.tensor([0, 1, 0, 0, -1, 0, 0]),
            "partial_crop": torch.tensor([0, 1, -1, -1, -1, 0, 0]),
            "obstruction": torch.tensor([0, 0, -1, -1, -1, 1, 0]),
            "closed_eye": torch.tensor([0, 0, -1, -1, -1, 0, 1]),
        }
        metrics = evaluate(model, [batch], config=self.model_config, failure_limit=2)
        for key, expected in (
            ("samples", 7),
            ("non_eye_count", 2),
            ("reference_box_count", 4),
            ("presence_precision", 0.8),
            ("presence_recall", 1),
            ("presence_false_negative_rate", 0),
            ("localizability_accuracy", 5 / 6),
            ("selective_presence_coverage", 4 / 6),
            ("selective_presence_error", 0.25),
            ("non_eye_rejection_rate", 0.5),
            ("false_positive_rate", 0.5),
            ("mean_iou", 0.75),
            ("localization_recall_at_0_5", 0.5),
            ("localization_recall_at_0_75", 0.25),
            ("abstention_rate", 3 / 7),
        ):
            with self.subTest(metric=key):
                self.assertEqual(metrics[key], expected)
        self.assertEqual(metrics["presence_f1"], 8 / 9)
        self.assertEqual(metrics["failure_examples"]["missed_localization"], {
            "count": 2, "image_ids": ["fixture-1", "fixture-5"],
        })
        self.assertEqual(metrics["failure_examples"]["false_eye_candidate"], {
            "count": 1, "image_ids": ["fixture-3"],
        })
        self.assertEqual(metrics["by_source_id"]["b"]["false_positive_rate"], 0.5)
        self.assertEqual(metrics["confusion_counts"]["true_negative"], 1)
        self.assertEqual(metrics["emitted_iou_quartiles"], [0.625, 0.75, 0.875])
        self.assertEqual(metrics["strata"]["full_face"]["abstention_rate"], 1)
        self.assertEqual(metrics["strata"]["partial_crop"]["localization_recall_at_0_5"], 0)
        self.assertEqual(metrics["strata"]["obstruction"]["abstention_rate"], 1)
        self.assertEqual(metrics["strata"]["closed_eye"]["localization_recall_at_0_5"], 1)

    def test_checkpoint_validation_and_quality_abstention(self):
        record = self.fixture("fixture-for-checkpoint", "train", box=[32, 16, 96, 48])
        path = self.root / "detector.pt"
        model = EyeLocalizationModel(self.model_config)
        with torch.no_grad():
            # Exercise the candidate path with scripted head values.
            model.presence_head[-1].weight.zero_()
            model.presence_head[-1].bias.fill_(10)
            model.localization_head.weight.zero_()
            model.localization_head.bias.fill_(10)
            model.box_head.weight.zero_()
        expected = save_checkpoint(path, model, data_kind="synthetic")
        self.assertEqual(expected, sha256(path.read_bytes()).hexdigest())
        opened = LearnedEyeDetector(path, expected_sha256=expected, allow_synthetic=True)
        default = LearnedEyeDetector(path, expected_sha256=expected)
        bad_hash = LearnedEyeDetector(path, expected_sha256="0" * 64, allow_synthetic=True)
        self.assertTrue(opened.available)
        self.assertFalse(default.available)
        self.assertFalse(bad_hash.available)
        with Image.open(self.root / record["image_id"]) as image:
            detection = opened(image)
        self.assertEqual(detection.status, "eye_detected")
        self.assertFalse(detection.visibility_established)
        result = assess_image(
            self.root / record["image_id"],
            config=QualityConfig(min_side=3, min_sharpness=0, min_contrast=0),
            detector=opened,
        )
        self.assertEqual(result.status, "UNCERTAIN")
        self.assertEqual(result.visibility, "unknown")
        self.assertEqual(result.eye_bbox, detection.bbox)
        self.assertIn("eye_region", result.measurements)

    def test_synthetic_checkpoint_cannot_reject_non_eyes(self):
        model = EyeLocalizationModel(self.model_config)
        with torch.no_grad():
            model.presence_head[-1].weight.zero_()
            model.presence_head[-1].bias.fill_(-10)
            model.localization_head.weight.zero_()
            model.localization_head.bias.fill_(-10)
        path = self.root / "synthetic-negative.pt"
        checksum = save_checkpoint(path, model, data_kind="synthetic")
        detector = LearnedEyeDetector(path, expected_sha256=checksum, allow_synthetic=True)
        self.assertTrue(detector.available)
        self.assertEqual(detector(Image.new("RGB", (96, 96))).status, "uncertain")


if __name__ == "__main__":
    unittest.main()
