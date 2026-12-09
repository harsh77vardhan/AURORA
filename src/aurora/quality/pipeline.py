from time import perf_counter
from PIL import Image
from .config import QualityConfig
from .schemas import QualityResult
from .image_validation import decode_image
from .eye_detection import EyeDetection, unavailable_detector
from .quality_metrics import measure
from .eligibility import quality_problems, FEEDBACK

def assess_image(path, config=None, detector=None):
    """Experimental, fail-closed gate. No bundled validated eye detector."""
    start = perf_counter()
    c = config if config is not None else QualityConfig()
    def result(status, eye, metrics, problems, uncertainty):
        return QualityResult(status, eye, metrics, tuple(problems),
                             tuple(FEEDBACK[p] for p in problems),
                             uncertainty, (perf_counter()-start)*1000)
    try:
        im = decode_image(path, c)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return result("REJECT", "not_evaluated", {}, ["invalid_input"], "Input not decoded")
    metrics = {"whole_image": measure(im, c.analysis_max_side)}
    try:
        detection = (detector or unavailable_detector)(im)
        if not isinstance(detection, EyeDetection):
            raise ValueError("invalid detector response")
        if detection.status not in {"unavailable", "uncertain", "not_eye", "eye_detected"}:
            raise ValueError("invalid detector status")
    except Exception:
        detection = EyeDetection("uncertain")
    eye = detection.status
    if eye == "not_eye":
        return result("REJECT", eye, metrics, ["not_eye"], "Detector decision is provisional")
    if eye != "eye_detected":
        issues = quality_problems(metrics["whole_image"], c)
        return result("UNCERTAIN", eye, metrics, issues + ["eye_not_established"],
                      "Eye presence not established; do not screen")
    b = detection.bbox
    if (not isinstance(b, tuple) or len(b) != 4 or
        any(type(x) is not int for x in b) or
        not (0 <= b[0] < b[2] <= im.width and 0 <= b[1] < b[3] <= im.height)):
        return result("UNCERTAIN", eye, metrics, ["visibility_uncertain"], "Invalid eye region")
    metrics["eye_region"] = measure(im.crop(b), c.analysis_max_side)
    issues = quality_problems(metrics["eye_region"], c)
    if issues:
        return result("RETAKE", eye, metrics, issues, "Heuristic thresholds are provisional")
    if detection.visibility_established is not True:
        return result("UNCERTAIN", eye, metrics, ["visibility_uncertain"], "Visibility not established")
    return result("ACCEPT", eye, metrics, [], "Experimental checks passed; not clinical eligibility")
