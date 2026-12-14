def quality_problems(m, c):
    """Apply the original technical heuristics for baseline comparisons."""
    issues = []
    if min(m["width"], m["height"]) < c.min_side:
        issues.append("low_resolution")
    if m["brightness"] < c.min_brightness or m["dark_fraction"] > c.max_dark_fraction:
        issues.append("too_dark")
    if m["brightness"] > c.max_brightness or m["bright_fraction"] > c.max_bright_fraction:
        issues.append("too_bright")
    if m["contrast"] < c.min_contrast:
        issues.append("low_contrast")
    if m["sharpness"] < c.min_sharpness:
        issues.append("possible_blur")
    return issues


def capture_checks(measurements, config):
    """Report when exposure or raster size limits interpretation of raw detail."""
    issues = quality_problems(measurements, config)
    dark = "too_dark" in issues
    bright = "too_bright" in issues
    if dark and bright:
        exposure = "mixed_limits"
    elif dark:
        exposure = "low"
    elif bright:
        exposure = "high"
    else:
        exposure = "within_heuristic_limits"

    if not measurements["sharpness_sample_count"]:
        sharpness = "insufficient_samples"
    elif dark or bright:
        sharpness = "exposure_limited"
    elif "possible_blur" in issues:
        sharpness = "possible_blur"
    else:
        sharpness = "within_heuristic_limits"
    if sharpness != "possible_blur" and "possible_blur" in issues:
        issues.remove("possible_blur")
    return issues, {"exposure": exposure, "sharpness": sharpness}


FEEDBACK = {
    "low_resolution": "Retake with the original camera resolution and avoid digital zoom.",
    "too_dark": "Move to brighter, even indirect light and retake.",
    "too_bright": "Move away from direct light or glare and retake.",
    "low_contrast": "Try even lighting without filters.",
    "possible_blur": "Tap the eye to focus, hold the camera steady, and retake.",
    "eye_not_established": "Frame one visible eye clearly and retake.",
    "invalid_input": "Choose a supported still JPEG, PNG, or WebP photo.",
    "not_eye": "Choose an external eye photograph.",
    "visibility_uncertain": "Frame one visible eye with room around it and retake.",
}


def retake_instructions(problems, *, eye_status):
    mixed_exposure = "too_dark" in problems and "too_bright" in problems
    instructions = []
    for problem in problems:
        if mixed_exposure and problem == "too_bright":
            continue
        if mixed_exposure and problem == "too_dark":
            message = "Use even indirect light to reduce bright glare and deep shadows, then retake."
        elif problem == "eye_not_established" and eye_status == "unavailable":
            message = "Automated eye localization is unavailable."
        else:
            message = FEEDBACK[problem]
        instructions.append(message)
    return tuple(instructions)
