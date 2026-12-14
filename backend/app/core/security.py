"""In-memory image upload validation and safe decoding for AURORA."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class PayloadTooLargeError(Exception):
    """Raised when an uploaded image exceeds the configured byte limit."""


class InvalidImageError(Exception):
    """Raised when an uploaded image is empty, unsupported, animated, or corrupt."""


@dataclass(frozen=True)
class DecodedImage:
    """Validated in-memory RGB image and basic non-PII metadata."""

    image: Image.Image
    width: int
    height: int
    format: str
    byte_size: int


def _detect_magic_format(raw_bytes: bytes) -> str | None:
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "WEBP"
    return None


def _to_rgb(image: Image.Image) -> Image.Image:
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode == "RGBA":
        background = Image.new("RGB", oriented.size, (255, 255, 255))
        background.paste(oriented, mask=oriented.split()[3])
        return background
    if oriented.mode != "RGB":
        return oriented.convert("RGB")
    return oriented.copy()


def validate_and_decode_image(
    raw_bytes: bytes,
    max_bytes: int = 10_000_000,
    max_pixels: int = 16_000_000,
) -> DecodedImage:
    """Validate magic bytes, size, and pixel bounds, then decode to RGB in memory.

    Never writes uploaded user images to disk and never trusts client filenames.
    """
    if not raw_bytes:
        raise InvalidImageError("Uploaded image payload is empty.")

    if len(raw_bytes) > max_bytes:
        raise PayloadTooLargeError(
            f"Uploaded image exceeds maximum allowed size of {max_bytes} bytes."
        )

    detected_format = _detect_magic_format(raw_bytes)
    if detected_format is None:
        raise InvalidImageError(
            "Unsupported image signature. Only JPEG, PNG, and WebP images are accepted."
        )

    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(io.BytesIO(raw_bytes)) as probe:
                if probe.format not in ALLOWED_IMAGE_FORMATS:
                    raise InvalidImageError(
                        f"Unsupported image format: {probe.format or 'unknown'}."
                    )
                if getattr(probe, "is_animated", False) or getattr(probe, "n_frames", 1) > 1:
                    raise InvalidImageError("Animated images are not supported.")

                width, height = probe.size
                if width <= 0 or height <= 0:
                    raise InvalidImageError("Image has non-positive dimensions.")
                if width * height > max_pixels:
                    raise InvalidImageError(
                        f"Image pixel count ({width * height}) exceeds limit ({max_pixels})."
                    )
                probe.verify()

            with Image.open(io.BytesIO(raw_bytes)) as loaded:
                loaded.load()
                rgb_image = _to_rgb(loaded)
                return DecodedImage(
                    image=rgb_image,
                    width=rgb_image.width,
                    height=rgb_image.height,
                    format=detected_format,
                    byte_size=len(raw_bytes),
                )
    except (PayloadTooLargeError, InvalidImageError):
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise InvalidImageError(f"Invalid or corrupt image payload: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels
