import numpy as np
from PIL import Image

def measure(image, max_side):
    width, height = image.size
    gray = image.convert("L")
    gray.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    a = np.asarray(gray, dtype=np.float64)
    if min(a.shape) >= 3:
        lap = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2]
               + a[1:-1, 2:] - 4 * a[1:-1, 1:-1])
        sharpness = float(lap.var())
    else:
        sharpness = 0.0
    return dict(width=width, height=height, analysis_width=gray.width,
                analysis_height=gray.height, brightness=float(a.mean()),
                contrast=float(a.std()), sharpness=sharpness,
                dark_fraction=float((a <= 15).mean()),
                bright_fraction=float((a >= 240).mean()))
