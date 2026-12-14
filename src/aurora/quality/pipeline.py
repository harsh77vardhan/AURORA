from math import isfinite
from time import perf_counter

from PIL import Image

from .config import QualityConfig
from .eligibility import capture_checks, retake_instructions
from .eye_detection import EyeDetection, unavailable_detector, valid_eye_box
from .image_validation import decode_image, decode_image_payload
from .quality_metrics import measure
from .schemas import QualityResult


def assess_image(path, config=None, detector=None, *, quality_predictor=None, research_accept_demo=False):
    """Assess a local file. The explicit ACCEPT demo is for synthetic interface tests."""
    return _assess(
        lambda config: decode_image(path, config), config, detector, quality_predictor,
        research_accept_demo=research_accept_demo,
    )


def assess_image_bytes(payload, config=None, detector=None, *, quality_predictor=None):
    """Validate encoded capture bytes and assess them once without a temporary file."""
    return _assess(
        lambda config: decode_image_payload(payload, config), config, detector, quality_predictor,
    )


def assess_decoded_image(image, config=None, detector=None, *, quality_predictor=None):
    """Assess RGB pixels from the bounded decoder without reopening or reorienting the image."""
    return _assess(lambda config: _verified_raster(image, config), config, detector, quality_predictor)


def _verified_raster(image, config):
    if (
        not isinstance(image, Image.Image) or image.mode != "RGB"
        or not 0 < image.width * image.height <= config.max_pixels
        or getattr(image, "n_frames", 1) != 1
        or image.getexif().get(274) in (2, 3, 4, 5, 6, 7, 8)
        or "transparency" in image.info
    ):
        raise ValueError("Expected bounded, oriented RGB pixels from the capture decoder")
    image.load()
    return image


def _assess(decode, config, detector, quality_predictor, *, research_accept_demo=False):
    start = perf_counter()
    c = config if config is not None else QualityConfig()

    def result(status, eye, metrics, problems, uncertainty, *, box=None, visibility="unknown"):
        return QualityResult(
            status,
            eye,
            metrics,
            tuple(problems),
            retake_instructions(problems, eye_status=eye),
            uncertainty,
            (perf_counter() - start) * 1000,
            eye_bbox=box,
            visibility=visibility,
        )

    try:
        im = decode(c)
    except (
        OSError, ValueError, TypeError, SyntaxError, Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        return result("REJECT", "not_evaluated", {}, ["invalid_input"], "Input not decoded")

    whole = measure(im, c.analysis_max_side)
    whole_issues, whole["technical_checks"] = capture_checks(whole, c)
    metrics = {"whole_image": whole}

    def measure_advisory(raster, scope):
        if quality_predictor is None:
            return
        try:
            scores = quality_predictor(raster.copy())
            measurements = {
                name: value for name, value in scores.items()
                if isinstance(name, str) and type(value) in (int, float)
                and isfinite(value) and 0 <= value <= 1
            }
        except Exception:  # noqa: BLE001 - An optional predictor cannot interrupt assessment.
            measurements = {}
        metrics["learned_quality"] = {
            "status": "experimental" if measurements else "unavailable",
            "scope": scope, "scores": measurements,
        }

    def abstain_without_region(eye, problem, uncertainty):
        measure_advisory(im, "whole_image")
        return result("UNCERTAIN", eye, metrics, [*whole_issues, problem], uncertainty)

    try:
        detection = detector(im.copy()) if detector is not None else unavailable_detector(im)
        if not isinstance(detection, EyeDetection) or detection.status not in {
            "unavailable", "uncertain", "not_eye", "eye_detected"
        }:
            raise ValueError("Invalid detector response")
        if type(detection.visibility_established) is not bool:
            raise ValueError("Invalid detector visibility flag")
        if detection.status != "eye_detected" and (
            detection.bbox is not None or detection.visibility_established is not False
        ):
            raise ValueError("Contradictory detector response")
    except Exception:  # noqa: BLE001 - An injected detector may fail outside this module.
        detection = EyeDetection("uncertain")

    eye = detection.status
    if eye == "not_eye":
        return result("REJECT", eye, metrics, ["not_eye"], "Detector decision is provisional")
    if eye != "eye_detected":
        return abstain_without_region(
            eye, "eye_not_established", "Eye presence not established; do not screen",
        )

    b = detection.bbox
    if not valid_eye_box(b, im.size):
        return abstain_without_region(
            "uncertain", "visibility_uncertain", "Invalid eye region",
        )

    region = im.crop(b)
    region_metrics = measure(region, c.analysis_max_side, regional=True)
    issues, region_metrics["technical_checks"] = capture_checks(region_metrics, c)
    metrics["eye_region"] = region_metrics
    measure_advisory(region, "eye_region")
    metrics["eye_region"]["border_margin_px"] = min(b[0], b[1], im.width - b[2], im.height - b[3])
    metrics["eye_region"]["image_area_fraction"] = (
        (b[2] - b[0]) * (b[3] - b[1]) / (im.width * im.height)
    )
    demo_visibility = research_accept_demo is True and detection.visibility_established is True
    visibility = "established" if demo_visibility else "unknown"
    if issues:
        return result(
            "RETAKE", eye, metrics, issues, "Heuristic thresholds are provisional",
            box=b, visibility=visibility,
        )
    if visibility == "unknown":
        return result(
            "UNCERTAIN", eye, metrics, ["visibility_uncertain"], "Visibility not established",
            box=b,
        )
    return result(
        "ACCEPT", eye, metrics, [], "Experimental checks passed; clinical eligibility is unverified",
        box=b, visibility=visibility,
    )
