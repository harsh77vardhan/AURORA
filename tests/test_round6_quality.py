import unittest
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

from aurora.quality.config import QualityConfig
from aurora.quality.eye_detection import EyeDetection
from aurora.quality.integration import assess_capture, assess_decoded_capture
from aurora.quality.quality_metrics import measure


class Round6QualityTests(unittest.TestCase):
    def test_regional_detail_has_brightness_scale_diagnostic(self):
        yy, xx = np.indices((64, 64))
        chart = (((yy // 8 + xx // 8) % 2) * 96 + 48).astype(np.uint8)
        sharp = measure(Image.fromarray(chart), 64, regional=True)
        dim = measure(Image.fromarray(chart // 2), 64, regional=True)
        blurred = measure(Image.fromarray(chart).filter(ImageFilter.GaussianBlur(2)), 64, regional=True)

        self.assertEqual(sharp["luma_percentiles"], {"p10": 48, "p50": 48, "p90": 144})
        self.assertEqual(sharp["sharpness_sample_count"], 62 * 62)
        self.assertEqual(sharp["sharpness"], dim["sharpness"] * 4)
        normalized = sharp["experimental_signals"]["contrast_normalized_sharpness"]
        self.assertAlmostEqual(normalized, dim["experimental_signals"]["contrast_normalized_sharpness"])
        self.assertGreater(normalized, blurred["experimental_signals"]["contrast_normalized_sharpness"])

    def test_dark_region_gives_exposure_feedback_before_focus(self):
        image = Image.new("RGB", (512, 512), (100, 100, 100))
        box = (128, 128, 384, 384)
        image.paste((8, 8, 8), box)

        def detector(_):
            return EyeDetection("eye_detected", box, visibility_established=True)

        response = assess_decoded_capture(
            image, detector=detector, quality_predictor=lambda _: {"blur": 1.0, "exposure": 0.0}
        )
        capture = response["capture"]
        whole = capture["measurements"]["whole_image"]
        region = capture["measurements"]["eye_region"]
        self.assertEqual(whole["technical_checks"]["exposure"], "within_heuristic_limits")
        self.assertEqual(region["technical_checks"], {"exposure": "low", "sharpness": "exposure_limited"})
        self.assertEqual(region["luma_percentiles"], {"p10": 8, "p50": 8, "p90": 8})
        self.assertEqual(capture["measurements"]["learned_quality"]["scope"], "eye_region")
        self.assertEqual(capture["status"], "RETAKE")
        self.assertIn("too_dark", capture["problems"])
        self.assertNotIn("possible_blur", capture["problems"])
        self.assertEqual(capture["visibility"], "unknown")
        self.assertFalse(response["screening_authorized"])

    def test_mixed_exposure_keeps_both_signals_with_one_helpful_instruction(self):
        image = Image.new("RGB", (256, 256), "black")
        image.paste("white", (128, 0, 256, 256))
        config = QualityConfig(max_dark_fraction=0.4, max_bright_fraction=0.4)

        def detector(raster):
            return EyeDetection("eye_detected", (0, 0, *raster.size))

        result = assess_decoded_capture(image, config, detector)["capture"]
        self.assertEqual(result["problems"], ("too_dark", "too_bright"))
        self.assertEqual(len(result["instructions"]), 1)
        self.assertIn("even indirect light", result["instructions"][0])
        self.assertEqual(result["measurements"]["eye_region"]["technical_checks"]["exposure"],
                         "mixed_limits")

    def test_invalid_region_still_reports_whole_image_hints(self):
        image = Image.new("RGB", (256, 256), "black")

        def detector(_):
            return EyeDetection("eye_detected", (-1, 0, 10, 10), visibility_established=True)

        def predictor(raster):
            self.assertEqual(raster.size, image.size)
            return {"blur": 0.7}

        response = assess_decoded_capture(image, detector=detector, quality_predictor=predictor)
        capture = response["capture"]
        self.assertEqual((capture["status"], capture["eye_status"]), ("UNCERTAIN", "uncertain"))
        self.assertIsNone(capture["eye_bbox"])
        self.assertIn("too_dark", capture["problems"])
        self.assertIn("visibility_uncertain", capture["problems"])
        self.assertNotIn("eye_region", capture["measurements"])
        self.assertEqual(capture["measurements"]["learned_quality"]["scope"], "whole_image")
        self.assertFalse(response["screening_authorized"])

    def test_no_laplacian_samples_do_not_trigger_blur_hint(self):
        result = assess_decoded_capture(Image.new("RGB", (1, 300), (127, 127, 127)))["capture"]
        measurements = result["measurements"]["whole_image"]
        self.assertEqual(measurements["sharpness_sample_count"], 0)
        self.assertEqual(measurements["technical_checks"]["sharpness"], "insufficient_samples")
        self.assertIn("low_resolution", result["problems"])
        self.assertNotIn("possible_blur", result["problems"])

    def test_unavailable_detector_does_not_request_an_unnecessary_retake(self):
        yy, xx = np.indices((256, 256))
        image = Image.fromarray((((yy + xx) % 2) * 120 + 50).astype(np.uint8)).convert("RGB")
        capture = assess_decoded_capture(image)["capture"]
        self.assertEqual(capture["status"], "UNCERTAIN")
        self.assertEqual(capture["problems"], ("eye_not_established",))
        self.assertEqual(capture["instructions"], ("Automated eye localization is unavailable.",))

    def test_animated_payload_rejects_in_both_entry_points(self):
        first = Image.new("RGB", (256, 256), "black")
        second = Image.new("RGB", first.size, "white")
        with BytesIO() as source:
            first.save(source, format="PNG", save_all=True, append_images=[second], duration=50)
            source.seek(0)
            encoded = assess_capture(source.getvalue())
            with Image.open(source) as image:
                decoded = assess_decoded_capture(image)

        for result in (encoded, decoded):
            capture = result["capture"]
            self.assertEqual((capture["status"], capture["eye_status"]), ("REJECT", "not_evaluated"))
            self.assertFalse(result["screening_authorized"])

    def test_decoded_entry_point_rejects_unreadable_lazy_raster(self):
        with BytesIO() as source:
            Image.new("RGB", (256, 256)).save(source, format="PNG")
            source.seek(0)
            lazy_image = Image.open(source)
            self.addCleanup(lazy_image.close)

        response = assess_decoded_capture(lazy_image)
        self.assertEqual(response["capture"]["status"], "REJECT")
        self.assertEqual(response["capture"]["eye_status"], "not_evaluated")
        self.assertFalse(response["screening_authorized"])


if __name__ == "__main__":
    unittest.main()
