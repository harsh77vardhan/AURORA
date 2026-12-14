import io
from pathlib import Path

from PIL import Image, ImageOps


def decode_image(path, config):
    """Bound encoded bytes and raster dimensions before loading pixels."""
    return decode_image_payload(read_image_payload(path, config), config)


def read_image_payload(path, config):
    """Read a local image without exceeding the encoded byte budget."""
    payload = bytearray()
    with Path(path).open("rb") as file:
        while len(payload) <= config.max_bytes:
            remaining = config.max_bytes + 1 - len(payload)
            chunk = file.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            payload.extend(chunk)
    return payload


def decode_image_payload(payload, config):
    """Decode the same bounded image bytes a caller can check for provenance."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("invalid_file_type")
    if not payload or memoryview(payload).nbytes > config.max_bytes:
        raise ValueError("invalid_file_size")

    with Image.open(io.BytesIO(payload), formats=("JPEG", "PNG", "WEBP")) as image:
        if image.format not in {"JPEG", "PNG", "WEBP"}:
            # JPEG identification can switch the plugin to MPO.
            raise ValueError("unsupported_format")
        if image.width * image.height > config.max_pixels:
            raise ValueError("pixel_limit_exceeded")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated_image")
        image.verify()

    with Image.open(io.BytesIO(payload), formats=("JPEG", "PNG", "WEBP")) as source:
        image = ImageOps.exif_transpose(source)
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        if has_alpha and image.convert("RGBA").getchannel("A").getextrema() != (255, 255):
            raise ValueError("transparent_image")
        rgb = image.convert("RGB")
        rgb.info.pop("transparency", None)
        return rgb
