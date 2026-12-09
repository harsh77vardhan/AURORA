from dataclasses import dataclass, fields
import math
import sys
import yaml

class _QualityConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        values = {}
        for name, value in self.construct_pairs(node, deep=deep):
            if type(name) is not str:
                raise ValueError("Expected string quality configuration keys")
            if name in values:
                raise ValueError(f"Duplicate quality configuration key: {name}")
            values[name] = value
        return values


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
            if type(v) not in (int, float) or (type(v) is float and not math.isfinite(v)):
                raise ValueError(f"Invalid {f.name}")
        for name in ("max_bytes", "max_pixels", "min_side", "analysis_max_side"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"Invalid {name}")
        if self.max_bytes >= sys.maxsize:
            raise ValueError("Invalid max_bytes")
        if self.min_side < 3 or not 3 <= self.analysis_max_side <= 2048:
            raise ValueError("Invalid analysis dimensions")
        if self.min_side ** 2 > self.max_pixels:
            raise ValueError("Inconsistent pixel limits")
        if not 0 <= self.min_brightness < self.max_brightness <= 255:
            raise ValueError("Invalid brightness range")
        if not 0 <= self.min_contrast <= 128 or not 0 <= self.min_sharpness <= sys.float_info.max:
            raise ValueError("Invalid quality thresholds")
        if not all(0 <= x <= 1 for x in (self.max_dark_fraction, self.max_bright_fraction)):
            raise ValueError("Invalid clipping thresholds")

    @classmethod
    def load(cls, path):
        try:
            with open(path, encoding="utf-8") as f:
                values = yaml.load(f, Loader=_QualityConfigLoader)
        except (yaml.YAMLError, RecursionError) as exc:
            raise ValueError("Invalid quality configuration YAML") from exc
        if not isinstance(values, dict):
            raise ValueError("Expected quality configuration mapping")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown quality configuration keys: {', '.join(sorted(unknown))}")
        return cls(**values)
