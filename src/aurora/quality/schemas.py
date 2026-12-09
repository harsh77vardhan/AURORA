from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class QualityResult:
    status: Literal["ACCEPT", "RETAKE", "REJECT", "UNCERTAIN"]
    eye_status: str
    measurements: dict
    problems: tuple[str, ...]
    instructions: tuple[str, ...]
    uncertainty: str
    processing_ms: float
    provisional: bool = True
