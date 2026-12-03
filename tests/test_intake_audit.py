"""Intake regression tests use synthetic images, not private clinical data."""
import csv
import importlib.util
from pathlib import Path
import shutil
import random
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


    def test_pixel_identical_different_encodings(self):
        image = self.image()
        reference = self.base / 'reference'
        reference.mkdir()
        with Image.open(image) as im:
            im.save(reference / 'same.bmp')
        result = self.run_audit(references=[reference])
        self.assertEqual(result['reference_overlap']['exact_incoming_images'], 0)
        self.assertEqual(result['reference_overlap']['pixel_exact_incoming_images'], 1)

    def test_transparent_background_matches_pipeline(self):
        image = Image.new('RGBA', (20, 10), (255, 0, 0, 0))
        image.save(self.root / 'transparent.png')
        reference = self.base / 'reference'
        reference.mkdir()
        Image.new('RGB', (20, 10), 'white').save(reference / 'white.bmp')
        result = self.run_audit(references=[reference])
        self.assertEqual(result['reference_overlap']['pixel_exact_incoming_images'], 1)

    def test_overlapping_roots_and_reference_output_rejected(self):
        self.image()
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.run_audit(references=[self.root])
        reference = self.base / 'reference'
        reference.mkdir()
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            intake.audit(self.root, reference / 'report', self.source, references=[reference])

    def test_empty_and_symlinked_reference_rejected(self):
        self.image()
        reference = self.base / 'reference'
        reference.mkdir()
        with self.assertRaisesRegex(ValueError, 'no supported images'):
            self.run_audit(references=[reference])
        (reference / 'link.png').symlink_to(self.root / 'eye.png')
        with self.assertRaisesRegex(ValueError, 'symlinks'):
            self.run_audit(references=[reference])

    def test_index_agrees_with_brute_force_and_counts_unique_images(self):
        rng = random.Random(42)
        hashes = [rng.getrandbits(64) for _ in range(60)]
        hashes += [h ^ (1 << 3) ^ (1 << 21) ^ (1 << 45) for h in hashes[:15]]
        records = [dict(source_id='reference_0' if i < 60 else 'fixture',
                        relative_path=str(i), sha256=str(i), pixel_sha256=str(i),
                        decode_status='ok', dhash=f'{h:016x}', mirror_dhash=f'{h:016x}')
                   for i, h in enumerate(hashes)]
        pairs = intake.find_duplicate_pairs(records[60:], records[:60])
        actual = {(int(p['left_path']), int(p['right_path'])) for p in pairs if p['scope']=='reference'}
        expected = {(i, j) for i in range(60, 75) for j in range(60)
                    if (hashes[i] ^ hashes[j]).bit_count() <= 3}
        self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            intake.find_duplicate_pairs(records[60:], records[:60], threshold=4)

    def test_no_overlap_does_not_establish_clinical_reliability(self):
        self.image()
        result = self.run_audit()
        self.assertTrue(result['technical_audit_complete'])
        self.assertFalse(result['clinical_reliability_established'])
        self.assertFalse(result['reference_comparison_complete'])

    def test_symlinks_rejected(self):
        path = self.image()
        (self.root / 'link.png').symlink_to(path)
        with self.assertRaisesRegex(ValueError, 'symlinks'):
            self.run_audit()


if __name__ == '__main__':
    unittest.main()
