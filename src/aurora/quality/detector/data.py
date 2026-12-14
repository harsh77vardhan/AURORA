"""Offline JSONL loading and reversible geometry for the experimental detector."""

import json
import math
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from ..config import QualityConfig
from ..eye_detection import EyeBox, valid_eye_box
from ..image_validation import decode_image_payload, read_image_payload

Box = tuple[float, float, float, float]
_LABELS = {"no": 0.0, "yes": 1.0, "unknown": -1.0}
_SPLITS = {"train", "validation", "internal_test", "external_test"}
_MODALITIES = {
    "smartphone_external_eye",
    "other_external_eye",
    "full_face",
    "non_eye_photo",
    "unsupported_imaging",
    "unknown",
}


@dataclass(frozen=True)
class LetterboxGeometry:
    width: int
    height: int
    image_size: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    @property
    def content_bounds(self) -> Box:
        return (
            self.left / self.image_size,
            self.top / self.image_size,
            (self.left + self.resized_width) / self.image_size,
            (self.top + self.resized_height) / self.image_size,
        )

    def to_model_box(self, box: EyeBox) -> Box:
        """Map an oriented pixel-edge box onto the normalized input canvas."""
        if not valid_eye_box(box, (self.width, self.height)):
            raise ValueError("Invalid original eye box")
        x0, y0, x1, y1 = box
        sx = self.resized_width / self.width
        sy = self.resized_height / self.height
        return (
            (self.left + sx * x0) / self.image_size,
            (self.top + sy * y0) / self.image_size,
            (self.left + sx * x1) / self.image_size,
            (self.top + sy * y1) / self.image_size,
        )

    def to_original_box(self, normalized_xyxy) -> EyeBox | None:
        """Clip a prediction to real pixels then enclose it in integer original bounds."""
        try:
            x0, y0, x1, y1 = (float(coordinate) for coordinate in normalized_xyxy)
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            return None

        left, top, right, bottom = self.content_bounds
        x0, y0 = max(left, x0), max(top, y0)
        x1, y1 = min(right, x1), min(bottom, y1)
        if x0 >= x1 or y0 >= y1:
            return None

        x0 = (x0 * self.image_size - self.left) * self.width / self.resized_width
        x1 = (x1 * self.image_size - self.left) * self.width / self.resized_width
        y0 = (y0 * self.image_size - self.top) * self.height / self.resized_height
        y1 = (y1 * self.image_size - self.top) * self.height / self.resized_height
        box = (
            max(0, math.floor(_snap_integer(x0))),
            max(0, math.floor(_snap_integer(y0))),
            min(self.width, math.ceil(_snap_integer(x1))),
            min(self.height, math.ceil(_snap_integer(y1))),
        )
        return box if valid_eye_box(box, (self.width, self.height)) else None


def _snap_integer(value: float) -> float:
    nearest = round(value)
    return nearest if math.isclose(value, nearest, rel_tol=1e-12, abs_tol=1e-10) else value


def _check_image_size(image_size: int) -> None:
    if type(image_size) is not int or image_size < 1:
        raise ValueError("image_size must be a positive integer")


def prepare_image(image: Image.Image, image_size: int) -> tuple[torch.Tensor, LetterboxGeometry]:
    """Return oriented, padded RGB in CHW order with values in [0, 1]."""
    _check_image_size(image_size)
    if image.getexif().get(274) in (2, 3, 4, 5, 6, 7, 8):
        image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    width, height = image.size
    if min(width, height) < 1:
        raise ValueError("Image dimensions must be positive")
    scale = image_size / max(width, height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    left = (image_size - resized_width) // 2
    top = (image_size - resized_height) // 2
    canvas = Image.new("RGB", (image_size, image_size))
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas.paste(resized, (left, top))
    pixels = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).to(torch.float32) / 255
    return pixels.contiguous(), LetterboxGeometry(
        width, height, image_size, resized_width, resized_height, left, top,
    )


@dataclass(frozen=True)
class EyeDetectionRecord:
    image_id: str
    source_id: str
    source_url: str
    license_id: str
    sha256: str
    width: int
    height: int
    eye_present: str
    eye_bbox_xyxy: EyeBox | None
    capture_modality: str
    patient_group: str | None
    duplicate_group: str | None
    parent_image_id: str | None
    device_group: str | None
    synthetic: bool
    split: str
    partial_crop: str
    obstruction: str
    eye_closed: str
    reviewer_agreement: str
    annotation_method: str


def _identifier(row: dict, name: str, *, nullable: bool = False) -> str | None:
    value = row[name]
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"Invalid {name}")
    return value


def _choice(row: dict, name: str, known) -> str:
    value = row[name]
    if not isinstance(value, str) or value not in known:
        raise ValueError(f"Invalid {name}")
    return value


def _parse_record(row: dict) -> EyeDetectionRecord:
    if not isinstance(row, dict) or type(row.get("schema_version")) is not int:
        raise ValueError("Expected a versioned JSONL annotation object")
    if row["schema_version"] != 1:
        raise ValueError("Only quality annotation schema version 1 is supported")

    image_id = _identifier(row, "image_id")
    stem = image_id.rsplit(".", 1)[0]
    if (
        not stem or Path(image_id).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}
        or any(symbol in image_id for symbol in "/\\:")
        or any(ord(symbol) < 32 for symbol in image_id)
    ):
        raise ValueError("image_id must be a flat still-photo filename")
    source_id = _identifier(row, "source_id")
    source_url = _identifier(row, "source_url")
    if not urlsplit(source_url).scheme:
        raise ValueError("source_url must be an absolute URI")
    license_id = _identifier(row, "license_id")
    checksum = _identifier(row, "sha256")
    if re.fullmatch(r"[a-f0-9]{64}", checksum) is None:
        raise ValueError("Invalid sha256")

    width, height = row["width"], row["height"]
    if any(type(side) is not int or side < 1 for side in (width, height)):
        raise ValueError("Invalid oriented dimensions")
    presence = _choice(row, "eye_present", _LABELS)
    bbox = row["eye_bbox_xyxy"]
    if bbox is not None:
        if (
            presence != "yes" or not isinstance(bbox, list)
            or not valid_eye_box(tuple(bbox), (width, height))
        ):
            raise ValueError("Invalid eye_bbox_xyxy for oriented image or eye presence")
        bbox = tuple(bbox)

    modality = _choice(row, "capture_modality", _MODALITIES)
    if modality == "non_eye_photo" and presence == "yes":
        raise ValueError("Non-eye photograph has contradictory positive eye presence")
    synthetic = row["synthetic"]
    if type(synthetic) is not bool:
        raise ValueError("synthetic must be a boolean")
    split = _choice(row, "split", _SPLITS | {"unassigned"})
    lineage = _identifier(row, "synthetic_method", nullable=True)
    parent = _identifier(row, "parent_image_id", nullable=True)
    if synthetic != (lineage is not None) or (not synthetic and parent is not None):
        raise ValueError("Invalid synthetic provenance")
    method = _choice(row, "annotation_method", {"manual", "synthetic_recipe", "imported", "mixed"})
    if not synthetic and method == "synthetic_recipe":
        raise ValueError("Authentic images cannot use synthetic-recipe annotations")
    if presence == "no" and any(row.get(flag) == "yes" for flag in ("eye_closed", "partial_crop")):
        raise ValueError("Non-eye annotations contradict closure or eye crop labels")
    if synthetic and split == "external_test":
        raise ValueError("Synthetic fixtures cannot enter the external test split")

    return EyeDetectionRecord(
        image_id, source_id, source_url, license_id, checksum, width, height, presence, bbox,
        modality, _identifier(row, "patient_group", nullable=True),
        _identifier(row, "duplicate_group", nullable=True), parent,
        _identifier(row, "device_group", nullable=True), synthetic, split,
        _choice(row, "partial_crop", _LABELS), _choice(row, "obstruction", _LABELS),
        _choice(row, "eye_closed", _LABELS),
        _choice(row, "reviewer_agreement", {
            "single_review", "agreed", "adjudicated", "disagreed", "unknown",
        }),
        method,
    )


def _unique_json_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON field {name!r}")
        result[name] = value
    return result


def load_records(manifest_path) -> tuple[EyeDetectionRecord, ...]:
    """Read v1 detector fields and check image identity and split provenance."""
    records = []
    with Path(manifest_path).open(encoding="utf-8") as manifest:
        for number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue
            try:
                record = _parse_record(json.loads(line, object_pairs_hook=_unique_json_object))
            except (KeyError, ValueError) as error:
                raise ValueError(f"Annotation line {number}: {error}") from error
            records.append(record)
    if not records:
        raise ValueError("Eye detection manifest has no annotation records")
    validate_split_groups(records)
    return tuple(records)


def validate_split_groups(records) -> None:
    """Reject cross-split subjects, exact/near duplicates and derivative families."""
    by_id = {}
    records = tuple(records)
    for record in records:
        key = record.image_id.casefold()
        if key in by_id:
            raise ValueError(f"Duplicate image_id {record.image_id!r}")
        by_id[key] = record

    split_by_group = {}
    parent_by_id = {}
    for record in records:
        if record.parent_image_id is not None:
            parent = by_id.get(record.parent_image_id.casefold())
            if parent is None or parent.image_id != record.parent_image_id:
                raise ValueError(f"Missing parent_image_id for {record.image_id}")
            if parent.split != record.split:
                raise ValueError(f"Parent and derivative must share one split: {record.image_id}")
            parent_by_id[record.image_id] = parent.image_id

        for field in ("patient_group", "duplicate_group", "sha256"):
            value = getattr(record, field)
            if value is None:
                continue
            prior = split_by_group.setdefault((field, value), record.split)
            if prior != record.split:
                raise ValueError(f"{field} {value!r} crosses {prior} and {record.split}")

    validated = set()
    for image_id, parent in parent_by_id.items():
        if image_id in validated:
            continue
        lineage = {image_id}
        while parent in parent_by_id and parent not in validated:
            if parent in lineage:
                raise ValueError(f"Cycle in derivative lineage at {parent!r}")
            lineage.add(parent)
            parent = parent_by_id[parent]
        validated.update(lineage)


def validate_hard_negative_ids(records, ids):
    """Return an explicit list of annotated non-eye controls without inventing labels."""
    controls = frozenset(ids)
    eligible = {
        item.image_id for item in records
        if item.eye_present == "no" and item.capture_modality == "non_eye_photo"
        and item.reviewer_agreement != "disagreed"
    }
    if not controls <= eligible:
        raise ValueError("Hard-negative IDs must reference known non-eye manifest rows")
    return controls


class EyeDetectionDataset(Dataset):
    """Load one assigned split from the common manifest and a flat local image directory."""

    def __init__(self, manifest_path, image_root, *, split: str, image_size: int = 224,
                 hard_negative_ids=(), reviewed_localizability=None):
        if split not in _SPLITS:
            raise ValueError(f"Unknown detector split: {split!r}")
        _check_image_size(image_size)
        records = load_records(manifest_path)
        self.hard_negative_ids = validate_hard_negative_ids(records, hard_negative_ids)
        self.records = tuple(record for record in records if record.split == split)
        if not self.records:
            raise ValueError(f"No annotations in the {split!r} split")
        self.image_root = Path(image_root).resolve(strict=True)
        if not self.image_root.is_dir():
            raise ValueError("Image root must be a directory")
        self.image_size = image_size
        self.reviewed_localizability = reviewed_localizability or {}
        self._quality_config = QualityConfig()

    def __len__(self) -> int:
        return len(self.records)

    def read_image(self, record):
        path = self.image_root / record.image_id
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Image asset must be a regular local file: {record.image_id}")
        payload = read_image_payload(path, self._quality_config)
        if sha256(payload).hexdigest() != record.sha256:
            raise ValueError(f"Image checksum does not match the manifest: {record.image_id}")
        image = decode_image_payload(payload, self._quality_config)
        if image.size != (record.width, record.height):
            raise ValueError(f"EXIF-oriented dimensions do not match the manifest: {record.image_id}")
        return image

    def __getitem__(self, index: int):
        record = self.records[index]
        pixels, geometry = prepare_image(self.read_image(record), self.image_size)

        reviewed = (
            record.image_id in self.reviewed_localizability
            and record.annotation_method in {"manual", "mixed"}
            and record.reviewer_agreement in {"single_review", "agreed", "adjudicated"}
        ) or (
            record.synthetic and record.annotation_method == "synthetic_recipe"
            and record.reviewer_agreement != "disagreed"
        )
        presence = _LABELS[record.eye_present] if reviewed else -1.0
        box_known = presence == 1 and record.eye_bbox_xyxy is not None
        bbox = geometry.to_model_box(record.eye_bbox_xyxy) if box_known else (0.0, 0.0, 0.0, 0.0)
        localizable = -1.0
        if box_known:
            localizable = 1.0
        elif presence == 0 or (presence == 1 and record.capture_modality == "full_face"):
            localizable = 0.0

        if reviewed and record.image_id in self.reviewed_localizability:
            localizable = _LABELS[self.reviewed_localizability[record.image_id]]
        return {
            "image": pixels,
            "image_id": record.image_id,
            "source_id": record.source_id,
            "capture_modality": record.capture_modality,
            "eye_present": torch.tensor(presence, dtype=torch.float32),
            "bbox": torch.tensor(bbox, dtype=torch.float32),
            "box_known": torch.tensor(box_known),
            "localizable": torch.tensor(localizable, dtype=torch.float32),
            "content_bounds": torch.tensor(geometry.content_bounds, dtype=torch.float32),
            "hard_negative": torch.tensor(record.image_id in self.hard_negative_ids, dtype=torch.int8),
            "full_face": torch.tensor(record.capture_modality == "full_face", dtype=torch.int8),
            "partial_crop": torch.tensor(_LABELS[record.partial_crop], dtype=torch.float32),
            "obstruction": torch.tensor(_LABELS[record.obstruction], dtype=torch.float32),
            "closed_eye": torch.tensor(_LABELS[record.eye_closed], dtype=torch.float32),
        }
