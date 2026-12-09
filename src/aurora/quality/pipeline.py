from time import perf_counter

from PIL import Image

from .config import QualityConfig
from .eligibility import FEEDBACK, quality_problems
from .eye_detection import EyeDetection, unavailable_detector, valid_eye_box
from .image_validation import decode_image
from .quality_metrics import measure
from .schemas import QualityResult


def assess_image(path, config=None, detector=None):
    """Run experimental quality checks with fail-closed eye eligibility."""
    start = perf_counter()
    c = config if config is not None else QualityConfig()

    def result(status, eye, metrics, problems, uncertainty, *, box=None, visibility="unknown"):
        return QualityResult(
            status,
            eye,
            metrics,
            tuple(problems),
            tuple(FEEDBACK[p] for p in problems),
            uncertainty,
            (perf_counter() - start) * 1000,
            eye_bbox=box,
            visibility=visibility,
        )

    try:
        im = decode_image(path, c)
    except (
        OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning,
    ):
        return result("REJECT", "not_evaluated", {}, ["invalid_input"], "Input not decoded")

    metrics = {"whole_image": measure(im, c.analysis_max_side)}
    try:
        detection = detector(im.copy()) if detector is not None else unavailable_detector(im)
        if not isinstance(detection, EyeDetection) or detection.status not in {
            "unavailable", "uncertain", "not_eye", "eye_detected"
        }:
            raise ValueError("Invalid detector response")
        if detection.status != "eye_detected" and (
            detection.bbox is not None or detection.visibility_established is not False
        ):
            raise ValueError("Contradictory detector response")
    except Exception:
        detection = EyeDetection("uncertain")

    eye = detection.status
    if eye == "not_eye":
        return result("REJECT", eye, metrics, ["not_eye"], "Detector decision is provisional")
    if eye != "eye_detected":
        issues = quality_problems(metrics["whole_image"], c)
        return result(
            "UNCERTAIN", eye, metrics, issues + ["eye_not_established"],
            "Eye presence not established; do not screen",
        )

    b = detection.bbox
    if not valid_eye_box(b, im.size):
        return result(
            "UNCERTAIN", "uncertain", metrics, ["visibility_uncertain"], "Invalid eye region",
        )

    metrics["eye_region"] = measure(im.crop(b), c.analysis_max_side, regional=True)
    metrics["eye_region"]["border_margin_px"] = min(b[0], b[1], im.width - b[2], im.height - b[3])
    metrics["eye_region"]["image_area_fraction"] = (
        (b[2] - b[0]) * (b[3] - b[1]) / (im.width * im.height)
    )
    visibility = "established" if detection.visibility_established is True else "unknown"
    issues = quality_problems(metrics["eye_region"], c)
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
