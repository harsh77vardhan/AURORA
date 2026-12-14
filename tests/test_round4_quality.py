import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from aurora.quality import assess_image
from aurora.quality.detector.readiness import audit_dataset, reviewed_mask_box
from aurora.quality.learned import (
    QUALITY_HEADS,
    quality_loss,
    quality_targets,
    technical_defect_comparison,
)


class Round4QualityTests(unittest.TestCase):
    def test_mask_bounds_use_selected_classes(self):
        mask = Image.new("P", (12, 8))
        mask.putpixel((0, 0), 5)
        mask.putpixel((3, 4), 2)
        mask.putpixel((8, 6), 3)
        self.assertEqual(reviewed_mask_box(mask, image_size=(12, 8), foreground_ids=(2, 3)),
                         (3, 4, 9, 7))
        self.assertIsNone(reviewed_mask_box(mask, image_size=(12, 8), foreground_ids=(4,)))
        with self.assertRaises(ValueError):
            reviewed_mask_box(mask, image_size=(8, 12), foreground_ids=(2,))

    def test_synthetic_eligibility_is_masked(self):
        targets = quality_targets({
            "synthetic": True, "annotation_method": "synthetic_recipe",
            "reviewer_agreement": "agreed", "eye_present": "yes", "eligibility_task": "v1",
            "eligibility": "uncertain", "visibility": "inadequate", "blur_type": "motion",
        })
        self.assertEqual(targets[0].item(), 1)
        self.assertEqual(targets[4].item(), -1)
        self.assertEqual(targets[-1].item(), -1)
        logits = torch.zeros((1, len(QUALITY_HEADS)), requires_grad=True)
        quality_loss(logits, targets.unsqueeze(0)).backward()
        self.assertEqual(logits.grad[0, 0].item(), -0.5)
        self.assertEqual(logits.grad[0, 4].item(), 0)

    def test_unknown_head_does_not_override_heuristic(self):
        arms = technical_defect_comparison(["possible_blur"], {"exposure": 0.95})
        self.assertEqual(arms["learned"], {"blur": None, "exposure": True})
        self.assertEqual(arms["hybrid"], {"blur": True, "exposure": True})

    def test_advisory_cannot_promote_eligibility(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "fixture.png"
            Image.new("RGB", (320, 300)).save(path)
            normal = assess_image(path)
            advice = assess_image(path, quality_predictor=lambda _: {
                "visibility_inadequate": 0.0, "eligibility_uncertain": 0.0,
                "invalid": float("nan"),
            })
            self.assertEqual(advice.status, normal.status)
            self.assertEqual(advice.problems, normal.problems)
            self.assertEqual(advice.instructions, normal.instructions)
            self.assertEqual(advice.visibility, "unknown")
            self.assertEqual(advice.measurements["learned_quality"]["scope"], "whole_image")
            self.assertNotIn("invalid", advice.measurements["learned_quality"]["scores"])

    def test_missing_permission_blocks_authentic_claim(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            image = root / "fixture.png"
            Image.new("RGB", (20, 12)).save(image)
            row = {
                "schema_version": 1, "image_id": image.name, "sha256": sha256(image.read_bytes()).hexdigest(),
                "synthetic": False, "synthetic_method": None, "parent_image_id": None,
                "source_id": "mock-source", "source_url": "https://example.test", "license_id": "mock",
                "width": 20, "height": 12, "eye_present": "yes", "eye_bbox_xyxy": [0, 1, 15, 9],
                "capture_modality": "smartphone_external_eye", "patient_group": "mock-group",
                "duplicate_group": None, "device_group": None, "split": "train",
                "partial_crop": "no", "obstruction": "unknown", "eye_closed": "unknown",
                "reviewer_agreement": "agreed", "annotation_method": "manual",
            }
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(row) + "\n")
            registry = {
                "mock-source": {"license_id": "mock", "terms_url": "https://example.test/license",
                                "review_reference": "mock-review", "local_research_allowed": True},
            }
            local, indices = audit_dataset(manifest, root, registry)
            cloud, _ = audit_dataset(manifest, root, registry, execution="cloud")
            self.assertEqual(local["status_counts"]["usable"], 1)
            self.assertEqual(indices["train"], [0])
            self.assertFalse(local["minimum_coverage_met"])
            self.assertEqual(cloud["status_counts"]["uncertain"], 1)


if __name__ == "__main__":
    unittest.main()
