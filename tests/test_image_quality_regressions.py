import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np
from PIL import Image, features

from aurora.quality import EyeDetection, OpenCVEyeDetector, QualityConfig, assess_image
from aurora.quality.image_validation import decode_image
from aurora.quality.quality_metrics import measure


ROOT = Path(__file__).resolve().parents[1]


class QualityRegressionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "fixture.png"

    def save(self, size=(256, 256)):
        Image.new("RGB", size, (90, 120, 180)).save(self.path)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_image_quality.py"), str(self.path), *args],
            text=True,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            check=False,
        )

    def test_png_and_jpeg_truncation(self):
        for image_format in ("PNG", "JPEG"):
            with self.subTest(image_format=image_format):
                Image.new("RGB", (256, 256)).save(self.path, format=image_format)
                payload = self.path.read_bytes()
                self.path.write_bytes(payload[: len(payload) // 2])
                self.assertEqual(assess_image(self.path).status, "REJECT")

    def test_size_boundary_and_pixel_limit(self):
        self.save((20, 21))
        size = self.path.stat().st_size
        config = QualityConfig(min_side=16, max_bytes=size, max_pixels=420)
        self.assertEqual(decode_image(self.path, config).size, (20, 21))
        with self.assertRaisesRegex(ValueError, "invalid_file_size"):
            decode_image(self.path, QualityConfig(max_bytes=size - 1))
        with self.assertRaisesRegex(ValueError, "pixel_limit_exceeded"):
            decode_image(self.path, QualityConfig(min_side=16, max_pixels=419))

    def test_pillow_decompression_warning_promoted_to_error(self):
        self.save((20, 21))
        with patch.object(Image, "MAX_IMAGE_PIXELS", 300), warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            self.assertEqual(assess_image(self.path).status, "REJECT")

    def test_png_alpha_rejects_transparency_but_allows_opaque_alpha(self):
        for alpha in (255, 254, 0):
            with self.subTest(alpha=alpha):
                Image.new("RGBA", (32, 32), (10, 20, 30, alpha)).save(self.path)
                result = assess_image(self.path)
                self.assertEqual(result.status, "UNCERTAIN" if alpha == 255 else "REJECT")

    def test_png_transparent_palette_entry_in_use(self):
        image = Image.new("P", (32, 32), 1)
        image.putpalette([0, 0, 0, 90, 120, 180] + [0] * (256 * 3 - 6))
        image.save(self.path, transparency=0)
        self.assertEqual(assess_image(self.path).status, "UNCERTAIN")
        image.putpixel((0, 0), 0)
        image.save(self.path, transparency=0)
        self.assertEqual(assess_image(self.path).status, "REJECT")

    def test_animated_supported_formats_are_rejected(self):
        first = Image.new("RGB", (32, 32), "red")
        second = Image.new("RGB", (32, 32), "blue")
        for image_format in ("PNG", "WEBP"):
            with self.subTest(image_format=image_format):
                if image_format == "WEBP" and not features.check("webp"):
                    continue
                first.save(
                    self.path, format=image_format, save_all=True, append_images=[second], duration=30
                )
                self.assertEqual(assess_image(self.path).status, "REJECT")

    def test_still_webp_detected_from_bytes(self):
        if not features.check("webp"):
            self.skipTest("Pillow build lacks WebP")
        Image.new("RGB", (32, 17)).save(self.path, format="WEBP")
        self.assertEqual(decode_image(self.path, QualityConfig()).size, (32, 17))

    def test_exif_orientation_applied_before_detection_and_bounds(self):
        exif = Image.Exif()
        exif[274] = 6
        pixels = np.full((75, 120, 3), 30, dtype=np.uint8)
        pixels[:25, :25] = 250
        Image.fromarray(pixels).save(self.path, format="JPEG", exif=exif)
        seen = []

        def detect(image):
            seen.append((image.size, image.getpixel((74, 0))[0], image.getpixel((0, 0))[0]))
            return EyeDetection("eye_detected", (10, 5, 75, 120))

        result = assess_image(self.path, detector=detect)
        self.assertEqual(seen, [((75, 120), 250, 30)])
        self.assertEqual(result.eye_bbox, (10, 5, 75, 120))
        self.assertEqual(result.measurements["eye_region"]["border_margin_px"], 0)
        self.assertEqual(result.visibility, "unknown")

    def test_yaml_reports_invalid_duplicate_unknown_and_non_string_keys(self):
        for invalid in (
            "min_side: [",
            "min_side: 224\nmin_side: 400",
            "extra: 1",
            "false: 1",
            "- 1",
            "min_sharpness: .inf",
            "max_bytes: " + "9" * 1000,
        ):
            with self.subTest(invalid=invalid[:40]):
                self.path.write_text(invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    QualityConfig.load(self.path)

    def test_cli_bad_yaml_has_usage_and_no_traceback(self):
        self.save()
        config = self.path.with_suffix(".yaml")
        config.write_text("min_side: [", encoding="utf-8")
        response = self.cli("--config", str(config))
        self.assertEqual(response.returncode, 2)
        self.assertIn("Invalid quality configuration YAML", response.stderr)
        self.assertNotIn("Traceback", response.stderr)
        self.assertEqual(response.stdout, "")

    def test_cli_json_is_provisional_if_model_unavailable(self):
        self.save()
        response = self.cli("--experimental-eye-model", str(self.path.with_suffix(".xml")))
        self.assertEqual(response.returncode, 0, response.stderr)
        data = json.loads(response.stdout)
        self.assertEqual(data["status"], "UNCERTAIN")
        self.assertEqual(data["eye_status"], "unavailable")
        self.assertIsNone(data["eye_bbox"])
        self.assertIs(data["provisional"], True)
        self.assertGreaterEqual(data["processing_ms"], 0)

    def test_detector_copy_and_falsey_callable(self):
        self.save()
        detector = Mock()
        detector.__bool__ = Mock(return_value=False)

        def detect(image):
            image.paste(0, (0, 0, *image.size))
            return EyeDetection("eye_detected", (0, 0, *image.size))

        detector.side_effect = detect
        result = assess_image(self.path, detector=detector)
        detector.assert_called_once()
        self.assertEqual(result.measurements["eye_region"]["brightness"],
                         result.measurements["whole_image"]["brightness"])

    def test_invalid_and_contradictory_detector_results_abstain(self):
        self.save()
        for response in (
            object(),
            EyeDetection("unexpected"),
            EyeDetection("not_eye", (0, 0, 1, 1)),
            EyeDetection("eye_detected", (False, 0, 256, 256), True),
            EyeDetection("eye_detected", (0, 0, 257, 256), True),
            EyeDetection("eye_detected", (0, 0, 0, 1), True),
        ):
            with self.subTest(response=response):
                result = assess_image(self.path, detector=lambda _: response)
                self.assertEqual((result.status, result.eye_status), ("UNCERTAIN", "uncertain"))
                self.assertIsNone(result.eye_bbox)

    def test_metrics_scale_and_saturation(self):
        stripes = np.tile(np.array([0, 255, 0, 255, 0, 255], dtype=np.uint8), (6, 1))
        result = measure(Image.fromarray(stripes), 32, regional=True)
        signals = result["experimental_signals"]
        self.assertEqual(result["bright_fraction"], 0.5)
        self.assertGreater(result["sharpness"], 0)
        self.assertEqual(signals["peak_tile_saturation_fraction"], 0.5)
        self.assertEqual(signals["gradient_axis_imbalance"], 1)
        self.assertIsNone(signals["vertical_edge_span_fraction"])
        tiny = measure(Image.new("RGB", (1, 300)), 32, regional=True)
        self.assertEqual((tiny["analysis_width"], tiny["analysis_height"]), (1, 32))
        self.assertEqual(tiny["sharpness"], 0)

    def test_missing_or_unverified_model_is_unavailable(self):
        for path in (None, self.path, self.path.with_suffix(".xml")):
            with self.subTest(path=path):
                if path == self.path:
                    self.path.write_text("not an approved model", encoding="utf-8")
                detector = OpenCVEyeDetector(path)
                self.assertFalse(detector.available)
                self.assertEqual(detector(Image.new("RGB", (32, 32))).status, "unavailable")

    def test_experimental_adapter_abstains_without_one_valid_candidate(self):
        detector = OpenCVEyeDetector()
        detector._classifier = Mock()
        raster = Image.new("RGB", (1001, 601))
        for boxes in ([], [(1, 2, 3, 4), (10, 20, 20, 20)], [(-1, 2, 3, 4)]):
            with self.subTest(boxes=boxes):
                detector._classifier.detectMultiScale.return_value = boxes
                self.assertEqual(detector(raster).status, "uncertain")
        detector._classifier.detectMultiScale.side_effect = RuntimeError
        self.assertEqual(detector(raster).status, "uncertain")

    def test_experimental_adapter_remaps_outward_and_cannot_accept(self):
        detector = OpenCVEyeDetector()
        detector._classifier = Mock()
        detector._classifier.detectMultiScale.return_value = [(20, 30, 120, 120)]
        expected = (39, 58, 274, 294)
        image = Image.new("RGB", (1001, 601))
        self.assertEqual(detector(image), EyeDetection("eye_detected", expected))
        checker = (np.indices((601, 1001)).sum(axis=0) % 2 * 150 + 50).astype(np.uint8)
        Image.fromarray(checker).save(self.path)
        result = assess_image(self.path, detector=detector)
        self.assertEqual((result.status, result.eye_status), ("UNCERTAIN", "eye_detected"))
        self.assertEqual(result.eye_bbox, expected)
        self.assertEqual(result.visibility, "unknown")

    def test_verified_native_model_can_run_when_provided(self):
        path = os.environ.get("AURORA_TEST_HAAR_MODEL")
        if path is None:
            self.skipTest("Set AURORA_TEST_HAAR_MODEL to the verified cascade path")
        detector = OpenCVEyeDetector(path)
        self.assertTrue(detector.available)
        self.assertEqual(detector(Image.new("RGB", (256, 256))).status, "uncertain")


if __name__ == "__main__":
    unittest.main()
