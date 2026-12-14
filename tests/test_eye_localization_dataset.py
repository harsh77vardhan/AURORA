"""Unit tests for eye localization v1 dataset builder and validator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_eye_localization_dataset import (
    CandidateRecord,
    build_jsonl_record,
    cluster_and_assign_splits,
    compute_hashes_and_dims,
    deduplicate_exact,
)
from scripts.validate_eye_localization_dataset import validate_dataset


def _make_png(path: Path, size: tuple[int, int], color: tuple[int, int, int], pattern: str = "horiz") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    for y in range(size[1]):
        for x in range(size[0]):
            if pattern == "horiz" and (y // 6) % 2 == 0:
                img.putpixel((x, y), (255 - color[0], 255 - color[1], color[2]))
            elif pattern == "vert" and (x // 6) % 2 == 0:
                img.putpixel((x, y), (color[0], 255 - color[1], 255 - color[2]))
            elif pattern == "diag" and ((x + y) // 8) % 2 == 0:
                img.putpixel((x, y), (255 - color[0], color[1], 255 - color[2]))
    img.save(path, format="PNG")


@pytest.mark.unit
def test_exact_dedup_and_group_split_isolation(tmp_path: Path) -> None:
    img_a = tmp_path / "a.png"
    img_a_dup = tmp_path / "a_dup.png"
    img_b = tmp_path / "b.png"
    _make_png(img_a, (64, 48), (10, 20, 30))
    _make_png(img_a_dup, (64, 48), (10, 20, 30))
    _make_png(img_b, (64, 48), (200, 100, 50))

    recs: list[CandidateRecord] = []
    for p, pg in [(img_a, "p1"), (img_a_dup, "p1"), (img_b, "p1")]:
        info = compute_hashes_and_dims(p)
        assert info is not None
        recs.append(
            CandidateRecord(
                source_id="drowsiness_yolo_v4",
                source_url="https://example.org/ds",
                license_id="MIT",
                local_path=p,
                ext=".png",
                eye_present="yes",
                eye_bbox_xyxy=[4, 4, 40, 30],
                capture_modality="other_external_eye",
                eye_closed="no",
                visibility="adequate",
                quality_grade="medium",
                eligibility="usable",
                patient_group=pg,
                duplicate_group=None,
                locked_split=None,
                notes="test",
                sha256=info["sha256"],
                pixel_sha256=info["pixel_sha256"],
                dhash_int=info["dhash_int"],
                mirror_int=info["mirror_int"],
                width=info["width"],
                height=info["height"],
            )
        )

    deduped, dropped = deduplicate_exact(recs)
    assert dropped == 1
    assert len(deduped) == 2

    splits, _ = cluster_and_assign_splits(deduped)
    # Same patient_group must stay in one split
    assert len(set(splits)) == 1


@pytest.mark.unit
def test_validator_accepts_valid_and_rejects_cross_split_leak(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    img1 = images_dir / "loc-000001.png"
    img2 = images_dir / "loc-000002.png"
    _make_png(img1, (80, 60), (20, 40, 60), pattern="horiz")
    _make_png(img2, (80, 60), (200, 210, 220), pattern="vert")

    info1 = compute_hashes_and_dims(img1)
    info2 = compute_hashes_and_dims(img2)
    assert info1 is not None and info2 is not None

    rec1 = CandidateRecord(
        source_id="drowsiness_yolo_v4",
        source_url="https://example.org/ds",
        license_id="MIT",
        local_path=img1,
        ext=".png",
        eye_present="yes",
        eye_bbox_xyxy=[5, 5, 50, 40],
        capture_modality="other_external_eye",
        eye_closed="no",
        visibility="adequate",
        quality_grade="medium",
        eligibility="usable",
        patient_group="pg1",
        duplicate_group=None,
        locked_split=None,
        notes="",
        **{k: info1[k] for k in ("sha256", "pixel_sha256", "dhash_int", "mirror_int", "width", "height")},
    )
    rec2 = CandidateRecord(
        source_id="household_objects_v4",
        source_url="https://example.org/neg",
        license_id="MIT",
        local_path=img2,
        ext=".png",
        eye_present="no",
        eye_bbox_xyxy=None,
        capture_modality="non_eye_photo",
        eye_closed="unknown",
        visibility="unknown",
        quality_grade="high",
        eligibility="unusable",
        patient_group=None,
        duplicate_group=None,
        locked_split=None,
        notes="",
        **{k: info2[k] for k in ("sha256", "pixel_sha256", "dhash_int", "mirror_int", "width", "height")},
    )

    jsonl_path = tmp_path / "annotations.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(build_jsonl_record(rec1, "loc-000001.png", "train")) + "\n")
        f.write(json.dumps(build_jsonl_record(rec2, "loc-000002.png", "validation")) + "\n")

    ok_summary = validate_dataset(jsonl_path, images_dir, verify_pixels=True)
    assert ok_summary["valid"] is True
    assert ok_summary["error_count"] == 0

    # Inject a patient_group leak across splits
    rec2_leak = build_jsonl_record(rec2, "loc-000002.png", "validation")
    rec2_leak["patient_group"] = "pg1"
    with jsonl_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(build_jsonl_record(rec1, "loc-000001.png", "train")) + "\n")
        f.write(json.dumps(rec2_leak) + "\n")

    bad_summary = validate_dataset(jsonl_path, images_dir, verify_pixels=True)
    assert bad_summary["valid"] is False
    assert bad_summary["cross_split_leaks"]["patient_group"] == 1
