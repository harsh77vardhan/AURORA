"""Deterministic package fixtures for the human-review training boundary."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from aurora.quality.detector.data import EyeDetectionDataset
from aurora.quality.detector.human_review import audit_human_review


class HumanReviewTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "annotations.jsonl"
        self.sources = self.root / "sources.json"
        self.reviews = self.root / "reviews.json"
        self.sources.write_text(json.dumps({
            "fixture": {"license_id": "CC0", "terms_url": "https://example.test/terms",
                        "review_reference": "fixture-rights", "local_research_allowed": True},
        }))
        self.rows, self.attestations = [], {}
        for split in ("train", "validation"):
            self.row(split, "smartphone_external_eye", "yes", [1, 2, 15, 14], "yes")
            self.row(split, "non_eye_photo", "no", None, "no")
            self.row(split, "full_face", "yes", None, "no")

    def row(self, split, modality, presence, box, localizable):
        idx = len(self.rows) + 1
        image_id = f"generated-{idx}.png"
        path = self.root / image_id
        Image.new("RGB", (20, 15), (80, 75, idx)).save(path)
        digest = sha256(path.read_bytes()).hexdigest()
        # These procedural files exercise the intake protocol, never a research training run.
        record = {
            "schema_version": 1, "image_id": image_id, "sha256": digest,
            "source_id": "fixture", "source_url": "https://example.test/fixtures", "license_id": "CC0",
            "width": 20, "height": 15, "capture_modality": modality,
            "patient_group": f"fixture-group-{idx}", "duplicate_group": f"fixture-dup-{idx}",
            "parent_image_id": None, "device_group": "fixture-camera", "synthetic": False,
            "synthetic_method": None, "eye_present": presence, "eye_bbox_xyxy": box,
            "partial_crop": "unknown", "obstruction": "unknown", "eye_closed": "unknown",
            "reviewer_agreement": "agreed", "annotation_method": "manual", "split": split,
        }
        self.rows.append(record)
        self.attestations[image_id] = {
            "image_sha256": digest, "review_reference": "fixture-review",
            "decision": "agreed", "reviewer_ids": ["reviewer-a", "reviewer-b"],
            "capture_protocol": "smartphone_rgb", "capture_cohort": "fixture-phone-indoor",
            "localizable": localizable,
        }
        return record

    def release(self):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.reviews.write_text(json.dumps({
            "schema_version": 1, "manifest_sha256": sha256(self.manifest.read_bytes()).hexdigest(),
            "source_registry_sha256": sha256(self.sources.read_bytes()).hexdigest(),
            "group_audit_reference": "fixture-split-audit", "records": self.attestations,
        }))

    def audit(self, **kwargs):
        self.release()
        return audit_human_review(self.manifest, self.root, self.sources, self.reviews, **kwargs)

    def test_label_coverage_without_arbitrary_sample_count(self):
        report, indices, targets = self.audit()
        self.assertTrue(report["minimum_coverage_met"])
        self.assertEqual(indices, {"train": [0, 1, 2], "validation": [0, 1, 2]})
        self.assertEqual(report["splits"]["validation"]["coverage"]["box_targets"], 1)
        self.assertEqual(report["splits"]["validation"]["matched_smartphone_cohorts"],
                         ["fixture-phone-indoor"])
        self.assertEqual(targets[self.rows[2]["image_id"]], "no")

    def test_unreviewed_imports_and_disagreements_are_not_accepted(self):
        self.rows[0]["annotation_method"] = "imported"
        self.rows[4]["reviewer_agreement"] = "disagreed"
        del self.attestations[self.rows[5]["image_id"]]
        report, indices, _ = self.audit()
        self.assertFalse(report["minimum_coverage_met"])
        self.assertEqual(indices, {"train": [1, 2], "validation": [0]})
        reasons = [entry["reason"] for entry in report["rejected_examples"]]
        self.assertTrue(any("manual or mixed" in reason for reason in reasons))
        self.assertTrue(any("unresolved" in reason for reason in reasons))
        self.assertIn("missing human review record", reasons)
        raw_dataset = EyeDetectionDataset(self.manifest, self.root, split="train")
        self.assertEqual(raw_dataset[0]["eye_present"].item(), -1)
        self.assertFalse(raw_dataset[0]["box_known"].item())
        self.assertEqual(raw_dataset[1]["eye_present"].item(), -1)

    def test_validation_requires_independent_review_and_capture_match(self):
        negative = self.attestations[self.rows[4]["image_id"]]
        negative["capture_cohort"] = "unmatched-protocol"
        self.rows[5]["reviewer_agreement"] = "single_review"
        face = self.attestations[self.rows[5]["image_id"]]
        face["decision"], face["reviewer_ids"] = "single_review", ["reviewer-a"]
        report, _, _ = self.audit()
        self.assertTrue(any("matched capture cohort" in item for item in report["blockers"]))
        self.assertTrue(any("single_review" in item["reason"] for item in report["rejected_examples"]))

    def test_unknown_and_explicit_partial_abstention_are_distinct(self):
        unknown = self.row("train", "smartphone_external_eye", "unknown", None, "unknown")
        partial = self.row("train", "smartphone_external_eye", "yes", None, "no")
        partial["partial_crop"] = "yes"
        report, indices, targets = self.audit()
        self.assertEqual(report["splits"]["train"]["coverage"]["unknown_held"], 1)
        self.assertNotIn(unknown["image_id"], targets)
        self.assertEqual(indices["train"], [0, 1, 2, 4])
        dataset = EyeDetectionDataset(self.manifest, self.root, split="train",
                                      reviewed_localizability=targets)
        self.assertEqual(dataset[4]["eye_present"].item(), 1)
        self.assertEqual(dataset[4]["localizable"].item(), 0)
        self.assertFalse(dataset[4]["box_known"].item())

    def test_manifest_correction_and_source_terms_invalidate_old_approval(self):
        self.release()
        self.rows[0]["eye_bbox_xyxy"] = [1, 2, 14, 14]
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        with self.assertRaisesRegex(ValueError, "exact annotation manifest"):
            audit_human_review(self.manifest, self.root, self.sources, self.reviews)
        self.release()
        self.sources.write_text("{}")
        with self.assertRaisesRegex(ValueError, "source registry hashes"):
            audit_human_review(self.manifest, self.root, self.sources, self.reviews)

    def test_cloud_rights_hash_mismatch_and_cross_split_groups(self):
        report, selected, _ = self.audit(execution="cloud")
        self.assertFalse(report["minimum_coverage_met"])
        self.assertFalse(selected["train"])
        self.attestations[self.rows[0]["image_id"]]["image_sha256"] = "0" * 64
        report, _, _ = self.audit()
        self.assertIn("image_sha256 differs from annotation bytes", report["reason_counts"])
        self.rows[3]["patient_group"] = self.rows[0]["patient_group"]
        with self.assertRaisesRegex(ValueError, "patient_group .* crosses"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
