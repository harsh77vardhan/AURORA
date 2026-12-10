def quality_problems(m, c):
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

FEEDBACK = {
    "low_resolution": "Use the original photo or capture at higher resolution.",
    "too_dark": "Use even, indirect ambient lighting.",
    "too_bright": "Avoid direct bright light and reflections.",
    "low_contrast": "Try even lighting without filters.",
    "possible_blur": "Hold the camera steady and let it focus.",
    "eye_not_established": "Ensure the eye is visible; automated eligibility is unavailable or uncertain.",
    "invalid_input": "Choose a valid, supported still photograph.",
    "not_eye": "Choose an external eye photograph.",
    "visibility_uncertain": "The required eye region could not be confirmed.",
}
