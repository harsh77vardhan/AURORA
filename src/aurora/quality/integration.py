"""Versioned technical capture responses for trusted backend callers."""

from dataclasses import asdict

from .pipeline import assess_decoded_image, assess_image_bytes


def assess_capture(payload, config=None, detector=None, *, quality_predictor=None):
    """Use this entry point for encoded JPEG, PNG or WebP bytes."""
    result = assess_image_bytes(payload, config, detector, quality_predictor=quality_predictor)
    return _response(result, detector, quality_predictor, "includes_decode")


def assess_decoded_capture(image, config=None, detector=None, *, quality_predictor=None):
    """Use after the bounded decoder has already returned oriented RGB pixels."""
    result = assess_decoded_image(image, config, detector, quality_predictor=quality_predictor)
    return _response(result, detector, quality_predictor, "excludes_decode")


def _artifact_status(adapter):
    artifact = getattr(adapter, "artifact", None)
    return {
        "available": adapter is not None and getattr(adapter, "available", False) is True,
        "artifact": artifact if isinstance(artifact, dict) else None,
    }


def _response(result, detector, quality_predictor, timing_scope):
    capture = asdict(result)
    capture["visibility"] = "unknown"
    # Keep a defensive boundary even if future internal research routing adds an acceptance path.
    if capture["status"] == "ACCEPT":
        capture["status"] = "UNCERTAIN"
        capture["uncertainty"] = "Technical acceptance requires independent review"
    return {
        "schema_version": 1,
        "screening_authorized": False,
        "scope": "technical_capture_research",
        "timing_scope": timing_scope,
        "box_coordinates": "exif_oriented_pixel_edges_xyxy",
        "capture": capture,
        "models": {
            "eye_localization": _artifact_status(detector),
            "learned_quality": _artifact_status(quality_predictor),
        },
    }
