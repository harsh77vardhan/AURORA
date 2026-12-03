"""Intake regression tests use synthetic images, not private clinical data."""
import csv
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

from PIL import Image

SPEC = importlib.util.spec_from_file_location('intake', Path(__file__).parents[1] / 'scripts/audit_incoming_data.py')
intake = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(intake)


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'incoming'
        self.root.mkdir()
        self.source = {'source_id': 'fixture', 'permission_status': 'verified'}

    def image(self, name='eye.png'):
        # Pattern avoids the all-zero dHash of solid-color fixtures.
        im = Image.new('RGB', (48, 32))
        im.putdata([(x * 5, y * 7, (x + y) * 3) for y in range(32) for x in range(48)])
        path = self.root / name
        im.save(path)
        return path

    def run_audit(self, **kwargs):
        return intake.audit(self.root, self.base / 'report', self.source, **kwargs)

    def test_corrupt_file_is_flagged_and_raw_files_preserved(self):
        image = self.image()
        before = image.read_bytes()
        (self.root / 'bad.jpg').write_bytes(b'broken jpeg')
        result = self.run_audit()
        self.assertEqual(result['corrupt'], 1)
        self.assertEqual(image.read_bytes(), before)
        self.assertEqual(result['review_complete_images'], 0)
        self.assertFalse(result['training_ready'])

    def test_exact_duplicate_against_existing_data(self):
        image = self.image()
        reference = self.base / 'reference'
        reference.mkdir()
        shutil.copyfile(image, reference / 'existing.png')
        result = self.run_audit(references=[reference])
        self.assertEqual(result['duplicate_pairs'], 1)
        self.assertTrue(result['reference_comparison_complete'])
        with (self.base / 'report/manifest.csv').open() as f:
            row = next(csv.DictReader(f))
        self.assertIn('duplicate_review_required', row['blockers'])

    def test_mirrored_near_duplicate_is_candidate(self):
        path = self.image()
        with Image.open(path) as im:
            intake.ImageOps.mirror(im).save(self.root / 'mirror.bmp')
        self.assertEqual(self.run_audit()['duplicate_pairs'], 1)

    def test_empty_directory_fails(self):
        with self.assertRaisesRegex(ValueError, 'empty audit'):
            self.run_audit()

    def test_output_cannot_overwrite_input_or_prior_review(self):
        self.image()
        with self.assertRaises(ValueError):
            intake.audit(self.root, self.root / 'report', self.source)
        self.run_audit()
        with self.assertRaisesRegex(ValueError, 'previous review'):
            self.run_audit()

    def test_stale_review_checksum_fails(self):
        self.image()
        reviews = self.base / 'reviews.csv'
        reviews.write_text('relative_path,sha256\neye.png,stale\n')
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.run_audit(reviews=reviews)

    def test_clinical_review_and_quality_are_independent(self):
        path = self.image()
        rows = intake.scan(self.root, 'fixture')
        row = rows[0]
        row.update(permission_reference='fixture permission', modality='external_eye',
                   clinical_label='Normal', label_definition='fixture definition',
                   label_provenance='fixture exam', reviewer_id='fixture reviewer',
                   review_status='clinician_verified', participant_id='fixture participant')
        self.assertIn('quality_review_pending_or_unusable', intake.blockers(row, self.source))
        for grade in ['usable_low', 'usable_medium', 'usable_high']:
            row['quality_grade'] = grade
            self.assertEqual(intake.blockers(row, self.source), [])
        row['quality_grade'] = 'unusable'
        self.assertIn('quality_review_pending_or_unusable', intake.blockers(row, self.source))
        self.assertTrue(path.exists())

    def test_permission_and_participant_are_required(self):
        self.image()
        row = intake.scan(self.root, 'fixture')[0]
        reasons = intake.blockers(row, {'permission_status': 'unverified'})
        self.assertIn('permission_pending', reasons)
        self.assertIn('participant_group_missing', reasons)

    def test_symlinks_rejected(self):
        path = self.image()
        (self.root / 'link.png').symlink_to(path)
        with self.assertRaisesRegex(ValueError, 'symlinks'):
            self.run_audit()


if __name__ == '__main__':
    unittest.main()
