from dataclasses import dataclass, fields
import math
import yaml

@dataclass(frozen=True)
class QualityConfig:
    max_bytes: int = 10_000_000
    max_pixels: int = 16_000_000
    min_side: int = 224
    analysis_max_side: int = 512
    min_brightness: float = 35
    max_brightness: float = 220
    min_contrast: float = 12
    min_sharpness: float = 35
    max_dark_fraction: float = 0.65
    max_bright_fraction: float = 0.45

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"Invalid {f.name}")
        for name in ("max_bytes", "max_pixels", "min_side", "analysis_max_side"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name)
        if self.min_side < 3 or not 3 <= self.analysis_max_side <= 2048:
            raise ValueError("Invalid analysis dimensions")
        if self.min_side ** 2 > self.max_pixels:
            raise ValueError("Inconsistent pixel limits")
        if not 0 <= self.min_brightness < self.max_brightness <= 255:
            raise ValueError("Invalid brightness range")
        if not 0 <= self.min_contrast <= 128 or self.min_sharpness < 0:
            raise ValueError("Invalid quality thresholds")
        if not all(0 <= x <= 1 for x in (self.max_dark_fraction, self.max_bright_fraction)):
            raise ValueError("Invalid clipping thresholds")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            values = yaml.safe_load(f)
        if not isinstance(values, dict):
            raise ValueError("Expected quality configuration mapping")
        return cls(**values)
