from pathlib import Path
import io
from PIL import Image, ImageOps, UnidentifiedImageError

def decode_image(path, config):
    """Bound encoded and decoded sizes before full decoding."""
    with Path(path).open("rb") as f:
        payload = f.read(config.max_bytes + 1)
    if not payload or len(payload) > config.max_bytes:
        raise ValueError("invalid_file_size")
    with Image.open(io.BytesIO(payload)) as im:
        if im.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("unsupported_format")
        if im.width * im.height > config.max_pixels:
            raise ValueError("pixel_limit_exceeded")
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("animated_image")
        im.verify()
    with Image.open(io.BytesIO(payload)) as im:
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or "transparency" in im.info:
            raise ValueError("transparent_image")
        return im.convert("RGB")
