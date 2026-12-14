import numpy as np
from PIL import Image


def measure(image, max_side, *, regional=False):
    width, height = image.size
    gray = image.convert("L")
    gray.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    luma = np.asarray(gray)
    a = luma.astype(np.float64)
    histogram = np.bincount(luma.ravel(), minlength=256)
    cumulative = histogram.cumsum()
    sample_count = 0
    if min(a.shape) >= 3:
        lap = (
            a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
        )
        sharpness = float(lap.var())
        sample_count = lap.size
    else:
        sharpness = 0.0
    result = {
        "width": width,
        "height": height,
        "analysis_width": gray.width,
        "analysis_height": gray.height,
        "brightness": float(a.mean()),
        "contrast": float(a.std()),
        "sharpness": sharpness,
        "sharpness_sample_count": sample_count,
        "dark_fraction": float(cumulative[15] / luma.size),
        "bright_fraction": float((luma.size - cumulative[239]) / luma.size),
        "luma_percentiles": {
            name: int(np.searchsorted(cumulative, percentile * luma.size))
            for name, percentile in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
        },
    }
    if regional and min(a.shape) >= 3:
        signals = _regional_signals(a)
        contrast = result["contrast"]
        signals["contrast_normalized_sharpness"] = sharpness / contrast**2 if contrast else None
        result["experimental_signals"] = signals
    return result


def _regional_signals(a):
    """Record local exposure, detail and structure for comparison with annotations."""
    dx = np.diff(a, axis=1)
    dy = np.diff(a, axis=0)
    horizontal_energy = float(np.mean(dx**2))
    vertical_energy = float(np.mean(dy**2))
    total_energy = horizontal_energy + vertical_energy

    row_energy = np.sum(np.abs(dy), axis=1)
    vertical_edge_span = None
    if row_energy.sum():
        cumulative = np.cumsum(row_energy) / row_energy.sum()
        first, last = np.searchsorted(cumulative, (0.1, 0.9))
        vertical_edge_span = (int(last) - int(first) + 1) / len(row_energy)

    tiles = [tile for row in np.array_split(a, 3) for tile in np.array_split(row, 3, axis=1)]
    tile_means = [float(tile.mean()) for tile in tiles]

    return {
        "darkest_tile_mean": min(tile_means),
        "brightest_tile_mean": max(tile_means),
        "peak_tile_saturation_fraction": max(float((tile >= 250).mean()) for tile in tiles),
        "low_texture_tile_fraction": sum(float(tile.std()) < 5 for tile in tiles) / len(tiles),
        "gradient_energy": total_energy / 2,
        "gradient_axis_imbalance": (
            (horizontal_energy - vertical_energy) / total_energy if total_energy else None
        ),
        "vertical_edge_span_fraction": vertical_edge_span,
    }
