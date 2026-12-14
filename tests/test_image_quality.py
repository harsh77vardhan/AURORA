import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
from aurora.quality import assess_image, QualityConfig, EyeDetection

class QualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "test.png"

    def save(self, value=120, size=(256,256)):
        Image.new("RGB", size, (value,)*3).save(self.path)

    def sharp(self):
        a = np.indices((256,256)).sum(axis=0) % 2 * 180 + 40
        Image.fromarray(a.astype("uint8")).save(self.path)

    def eye(self, image):
        return EyeDetection("eye_detected", (0,0,image.width,image.height), True)

    def test_invalid(self):
        self.path.write_bytes(b"invalid")
        self.assertEqual(assess_image(self.path).status, "REJECT")

    def test_small(self):
        self.save(size=(32,32))
        self.assertIn("low_resolution", assess_image(self.path, detector=self.eye).problems)

    def test_dark(self):
        self.save(0)
        self.assertIn("too_dark", assess_image(self.path, detector=self.eye).problems)

    def test_bright(self):
        self.save(255)
        self.assertIn("too_bright", assess_image(self.path, detector=self.eye).problems)

    def test_blur(self):
        self.save()
        r = assess_image(self.path, detector=self.eye)
        self.assertEqual(r.status, "RETAKE")
        self.assertIn("possible_blur", r.problems)

    def test_sharp_non_eye(self):
        self.sharp()
        self.assertEqual(assess_image(self.path, detector=lambda _: EyeDetection("not_eye")).status, "REJECT")

    def test_missing_detector(self):
        self.sharp()
        self.assertEqual(assess_image(self.path).status, "UNCERTAIN")

    def test_detector_error(self):
        self.sharp()
        def fail(_):
            raise RuntimeError("unavailable")
        self.assertEqual(assess_image(self.path, detector=fail).status, "UNCERTAIN")

    def test_invalid_region(self):
        self.sharp()
        r = assess_image(self.path, detector=lambda _: EyeDetection("eye_detected", (-1,0,256,256), True))
        self.assertEqual(r.status, "UNCERTAIN")

    def test_visibility_unknown(self):
        self.sharp()
        r = assess_image(self.path, detector=lambda _: EyeDetection("eye_detected", (0,0,256,256)))
        self.assertEqual(r.status, "UNCERTAIN")

    def test_mock_accept(self):
        self.sharp()
        self.assertEqual(assess_image(self.path, detector=self.eye).status, "UNCERTAIN")
        demo = assess_image(self.path, detector=self.eye, research_accept_demo=True)
        self.assertEqual(demo.status, "ACCEPT")

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            QualityConfig(min_brightness=250)

    def test_unsupported(self):
        p = self.path.with_suffix(".gif")
        Image.new("RGB", (256,256)).save(p)
        self.assertEqual(assess_image(p).status, "REJECT")

    def test_pixel_limit(self):
        self.save()
        c = QualityConfig(min_side=16, max_pixels=10000)
        self.assertEqual(assess_image(self.path, c).status, "REJECT")

if __name__ == "__main__":
    unittest.main()
