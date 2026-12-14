"""Regression tests for Round 4 Claude Audit Remediation (Priorities 1-6)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_gpu_training_pipeline as gpu_pipe

from aurora.data.config import PreprocessingConfig
from aurora.models.inference import (
    ImageDecodeError,
    decode_image_bounded,
    load_checkpoint_for_inference,
    predict_image,
)
from aurora.models.model import build_model


def _make_png(
    path: Path,
    size: tuple[int, int] = (32, 32),
    mode: str = "RGB",
    color: tuple[int, ...] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if color is None:
        color = (120, 80, 60, 128) if mode == "RGBA" else (120, 80, 60)
    Image.new(mode, size, color=color).save(path, format="PNG")


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _base_manifest_rows(tmp_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    specs = [
        ("id1", "train", "Normal", "Normal", "g1"),
        ("id2", "train", "Cataract", "Abnormal", "g2"),
        ("id3", "val", "Normal", "Normal", "g3"),
        ("id4", "val", "Cataract", "Abnormal", "g4"),
        ("id5", "test", "Normal", "Normal", "g5"),
        ("id6", "test", "Cataract", "Abnormal", "g6"),
    ]
    for idx, (img_id, sp, lbl, blbl, gid) in enumerate(specs):
        p = tmp_path / "imgs" / f"{img_id}.png"
        _make_png(p, color=(100 + idx * 20, 80, 60))
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(
            {
                "variant_id": "05_binary_normal_vs_abnormal_v1",
                "image_id": img_id,
                "source_id": "mobile",
                "split": sp,
                "label": lbl,
                "binary_label": blbl,
                "curation_status": "research_retained",
                "research_eligibility": "research_only",
                "group_id": gid,
                "sha256": sha,
                "prepared_sha256": sha,
                "image_path": f"imgs/{img_id}.png",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Priority 1 & 4 & 5: Manifest leakage, label column, and curation status
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_rejects_cross_split_group_and_sha_and_contradictory_labels(tmp_path: Path) -> None:
    pre = PreprocessingConfig()

    # 1. Cross-split group_id leak (reproduces Claude P1-1)
    rows_g = _base_manifest_rows(tmp_path)
    rows_g[5]["group_id"] = rows_g[0]["group_id"]
    m_g = tmp_path / "leak_group.csv"
    _write_manifest(m_g, rows_g)
    with pytest.raises(ValueError, match="group_id"):
        gpu_pipe.build_dataloaders_from_manifest(
            m_g, pre, ("Cataract", "Normal"), tmp_path, batch_size=2, num_workers=0, pin_memory=False, seed=42
        )

    # 2. Cross-split sha256 leak
    rows_s = _base_manifest_rows(tmp_path)
    rows_s[5]["sha256"] = rows_s[0]["sha256"]
    m_s = tmp_path / "leak_sha.csv"
    _write_manifest(m_s, rows_s)
    with pytest.raises(ValueError, match="sha256"):
        gpu_pipe.build_dataloaders_from_manifest(
            m_s, pre, ("Cataract", "Normal"), tmp_path, batch_size=2, num_workers=0, pin_memory=False, seed=42
        )

    # 3. Duplicate image_id
    rows_d = _base_manifest_rows(tmp_path)
    rows_d[1]["image_id"] = rows_d[0]["image_id"]
    m_d = tmp_path / "dup_id.csv"
    _write_manifest(m_d, rows_d)
    with pytest.raises(ValueError, match="Duplicate image_id"):
        gpu_pipe.build_dataloaders_from_manifest(
            m_d, pre, ("Cataract", "Normal"), tmp_path, batch_size=2, num_workers=0, pin_memory=False, seed=42
        )

    # 4. Contradictory labels for identical sha256 within same split
    rows_c = _base_manifest_rows(tmp_path)
    rows_c[1]["sha256"] = rows_c[0]["sha256"]
    m_c = tmp_path / "contra.csv"
    _write_manifest(m_c, rows_c)
    with pytest.raises(ValueError, match="Contradictory labels"):
        gpu_pipe.build_dataloaders_from_manifest(
            m_c, pre, ("Cataract", "Normal"), tmp_path, batch_size=2, num_workers=0, pin_memory=False, seed=42
        )


@pytest.mark.unit
def test_rejects_prohibited_variant_01_and_disallowed_curation_status(tmp_path: Path) -> None:
    pre = PreprocessingConfig()

    rows_v1 = _base_manifest_rows(tmp_path)
    rows_v1[0]["variant_id"] = "01_original_baseline_reference"
    m_v1 = tmp_path / "v01.csv"
    _write_manifest(m_v1, rows_v1)
    with pytest.raises(ValueError, match="prohibited leaky reference"):
        gpu_pipe.build_dataloaders_from_manifest(
            m_v1, pre, ("Cataract", "Normal"), tmp_path, batch_size=2, num_workers=0, pin_memory=False, seed=42
        )

    rows_st = _base_manifest_rows(tmp_path)
    rows_st[0]["curation_status"] = "unreviewed"
    m_st = tmp_path / "bad_status.csv"
    _write_manifest(m_st, rows_st)
    with pytest.raises(ValueError, match="disallowed curation_status"):
        gpu_pipe.build_dataloaders_from_manifest(
            m_st, pre, ("Cataract", "Normal"), tmp_path, batch_size=2, num_workers=0, pin_memory=False, seed=42
        )


@pytest.mark.unit
def test_binary_label_column_mapping_and_mismatch_rejection(tmp_path: Path) -> None:
    pre = PreprocessingConfig()
    rows = _base_manifest_rows(tmp_path)
    m_bin = tmp_path / "v05_like.csv"
    _write_manifest(m_bin, rows)

    _, class_to_idx, split_counts = gpu_pipe.build_dataloaders_from_manifest(
        m_bin,
        pre,
        ("Abnormal", "Normal"),
        tmp_path,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        seed=42,
        label_column="binary_label",
    )
    assert class_to_idx == {"Abnormal": 0, "Normal": 1}
    assert split_counts["train"] == {"Abnormal": 1, "Normal": 1}

    # Asking for binary class names with multiclass 'label' column must fail loudly
    with pytest.raises(ValueError, match="Unexpected label"):
        gpu_pipe.build_dataloaders_from_manifest(
            m_bin,
            pre,
            ("Abnormal", "Normal"),
            tmp_path,
            batch_size=2,
            num_workers=0,
            pin_memory=False,
            seed=42,
            label_column="label",
        )


# ---------------------------------------------------------------------------
# Priority 2: Two-stage training transitions, early stopping & resume
# ---------------------------------------------------------------------------


def _write_two_stage_config(
    path: Path,
    *,
    s1_epochs: int = 3,
    s2_epochs: int = 2,
    s2_enabled: bool = True,
    patience: int = 1,
    resume_from: str | None = None,
) -> None:
    cfg = {
        "experiment": {
            "name": "test_two_stage",
            "preprocessing_config": "configs/public_preprocessing_config.yaml",
            "dataset_version": "synthetic",
        },
        "data": {"normal_class_name": "Normal"},
        "model": {
            "architecture": "mobilenet_v3_large",
            "pretrained": False,
            "num_classes": 2,
            "class_names": ["Abnormal", "Normal"],
            "dropout": 0.2,
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
            "class_weighting": "none",
            "loss": {"name": "CrossEntropyLoss", "label_smoothing": 0.0},
            "stage1": {"epochs": s1_epochs, "learning_rate": 0.001},
            "stage2": {"enabled": s2_enabled, "unfreeze_backbone": True, "epochs": s2_epochs, "learning_rate": 0.0001},
            "early_stopping": {"enabled": True, "monitor": "val_loss", "patience": patience, "min_delta": 0.0},
            "random_seed": 42,
            "deterministic": True,
            "device": "cpu",
            "resume_from": resume_from,
        },
        "checkpoints": {"checkpoint_dir": str(path.parent / "ckpt"), "trained_dir": str(path.parent / "trn")},
        "evaluation": {"reports_dir": str(path.parent / "rep"), "eval_split": "test"},
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def _fake_run_factory(val_losses: list[float]):
    call_idx = {"val": 0}

    def _fake_run_epoch(**kwargs: Any) -> dict[str, Any]:
        phase = str(kwargs["phase"])
        if phase.endswith(":val"):
            i = min(call_idx["val"], len(val_losses) - 1)
            loss = val_losses[i]
            call_idx["val"] += 1
            return {"loss": loss, "accuracy": 0.5, "macro_f1": 0.5, "roc_auc_macro_ovr": 0.5}
        return {"loss": 0.5, "accuracy": 0.5, "macro_f1": 0.5, "roc_auc_macro_ovr": 0.5}

    return _fake_run_epoch


@pytest.mark.unit
def test_two_stage_early_stopping_and_resume_scenarios(tmp_path: Path) -> None:
    pre = PreprocessingConfig()
    rows = _base_manifest_rows(tmp_path)
    m_path = tmp_path / "manifest.csv"
    _write_manifest(m_path, rows)

    def run_case(
        case_name: str,
        *,
        s1_epochs: int,
        s2_epochs: int,
        s2_enabled: bool,
        patience: int,
        val_losses: list[float],
        resume_path: Path | None = None,
    ) -> dict[str, Any]:
        case_dir = tmp_path / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = case_dir / "cfg.yaml"
        _write_two_stage_config(
            cfg_path, s1_epochs=s1_epochs, s2_epochs=s2_epochs, s2_enabled=s2_enabled, patience=patience
        )
        dls, c2i, sc = gpu_pipe.build_dataloaders_from_manifest(
            m_path, pre, ("Abnormal", "Normal"), tmp_path, batch_size=2, num_workers=0, pin_memory=False, seed=42, label_column="binary_label"
        )
        argv = ["--config", str(cfg_path), "--manifest", str(m_path), "--prepared-root", str(tmp_path), "--label-column", "binary_label", "--output-dir", str(case_dir / "out")]
        if resume_path is not None:
            argv.extend(["--resume", str(resume_path)])
        args = gpu_pipe.parse_args(argv)

        with (
            patch.object(gpu_pipe, "build_dataloaders_from_manifest", return_value=(dls, c2i, sc)),
            patch.object(gpu_pipe, "_run_epoch", side_effect=_fake_run_factory(val_losses)),
            patch.object(
                gpu_pipe,
                "evaluate_with_binary_metrics",
                return_value={
                    "accuracy": 0.5,
                    "macro_f1": 0.5,
                    "macro_precision": 0.5,
                    "macro_recall": 0.5,
                    "weighted_precision": 0.5,
                    "weighted_recall": 0.5,
                    "weighted_f1": 0.5,
                    "roc_auc_macro_ovr": 0.5,
                    "confusion_matrix": [[1, 0], [0, 1]],
                    "per_class": {},
                    "binary_abnormal_vs_normal": {"sensitivity": 1.0, "specificity": 1.0, "binary_roc_auc": 1.0, "positive_class": "Abnormal", "negative_class": "Normal"},
                },
            ),
            patch.object(gpu_pipe, "save_evaluation_artifacts", return_value={"metrics_json": str(case_dir / "out/reports/metrics.json"), "classification_report_txt": str(case_dir / "out/reports/cr.txt")}),
        ):
            (case_dir / "out/reports").mkdir(parents=True, exist_ok=True)
            (case_dir / "out/reports/cr.txt").write_text("", encoding="utf-8")
            (case_dir / "out/reports/metrics.json").write_text("{}", encoding="utf-8")
            return gpu_pipe.run_pipeline(args)

    # 1. Stage 1 early stopping followed by Stage 2
    r1 = run_case("s1_es", s1_epochs=4, s2_epochs=2, s2_enabled=True, patience=1, val_losses=[0.5, 0.8, 0.4, 0.3])
    meta1 = json.loads((Path(r1["experiment_dir"]) / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta1["stages_early_stopped"] == ["stage_1"]
    assert meta1["stages_completed"] == ["stage_1", "stage_2"]

    # 2. Stage 2 early stopping
    r2 = run_case("s2_es", s1_epochs=1, s2_epochs=4, s2_enabled=True, patience=1, val_losses=[0.5, 0.4, 0.9])
    meta2 = json.loads((Path(r2["experiment_dir"]) / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta2["stages_early_stopped"] == ["stage_2"]
    assert meta2["stages_completed"] == ["stage_1", "stage_2"]

    # 3. Stage 2 disabled intentionally
    r3 = run_case("s2_off", s1_epochs=2, s2_epochs=2, s2_enabled=False, patience=2, val_losses=[0.5, 0.4])
    meta3 = json.loads((Path(r3["experiment_dir"]) / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta3["stages_completed"] == ["stage_1"]
    assert meta3["stages_skipped"] == ["stage_2"]

    # 4. Resume within Stage 1 -> finishes Stage 1 & runs Stage 2
    r_s1_partial = run_case("res_s1_part", s1_epochs=1, s2_epochs=0, s2_enabled=False, patience=5, val_losses=[0.5])
    ckpt_s1 = Path(r_s1_partial["best_checkpoint"])
    r_s1_resumed = run_case("res_s1_full", s1_epochs=2, s2_epochs=1, s2_enabled=True, patience=5, val_losses=[0.4, 0.3], resume_path=ckpt_s1)
    meta4 = json.loads((Path(r_s1_resumed["experiment_dir"]) / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta4["stages_completed"] == ["stage_1", "stage_2"]
    assert meta4["epochs_completed"] == 3

    # 5. Resume within Stage 2 -> skips Stage 1
    r_s2_partial = run_case("res_s2_part", s1_epochs=1, s2_epochs=1, s2_enabled=True, patience=5, val_losses=[0.5, 0.4])
    ckpt_s2 = Path(r_s2_partial["best_checkpoint"])
    r_s2_resumed = run_case("res_s2_full", s1_epochs=1, s2_epochs=2, s2_enabled=True, patience=5, val_losses=[0.3], resume_path=ckpt_s2)
    meta5 = json.loads((Path(r_s2_resumed["experiment_dir"]) / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta5["stages_skipped"] == ["stage_1"]
    assert meta5["stages_completed"] == ["stage_2"]

    # 6. Missing resume checkpoint fails loudly
    with pytest.raises(FileNotFoundError, match="Resume checkpoint not found"):
        run_case("res_missing", s1_epochs=1, s2_epochs=1, s2_enabled=True, patience=2, val_losses=[0.5], resume_path=tmp_path / "missing.pt")


# ---------------------------------------------------------------------------
# Priority 3 & 6: Checkpoint isolation, SHA-256 pinning & bounded image decode
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_gpu_template_isolates_checkpoint_dir_and_sha256_pinning(tmp_path: Path) -> None:
    cpu_cfg = yaml.safe_load((REPO_ROOT / "configs/training_config.yaml").read_text(encoding="utf-8"))
    gpu_cfg = yaml.safe_load((REPO_ROOT / "configs/training_gpu_template.yaml").read_text(encoding="utf-8"))
    assert cpu_cfg["checkpoints"]["checkpoint_dir"] != gpu_cfg["checkpoints"]["checkpoint_dir"]

    model, _ = build_model("mobilenet_v3_large", num_classes=2, pretrained=False, freeze_backbone=True)
    ckpt = tmp_path / "isolated.pt"
    torch.save(
        {
            "architecture": "mobilenet_v3_large",
            "num_classes": 2,
            "dropout": 0.2,
            "class_to_idx": {"Abnormal": 0, "Normal": 1},
            "model_state_dict": model.state_dict(),
        },
        ckpt,
    )
    good_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    _, _, meta = load_checkpoint_for_inference(ckpt, expected_sha256=good_sha)
    assert meta["sha256"] == good_sha

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_checkpoint_for_inference(ckpt, expected_sha256="0" * 64)


@pytest.mark.unit
def test_bounded_image_decode_rejects_oversized_corrupt_and_transparent(tmp_path: Path) -> None:
    good = tmp_path / "good.png"
    _make_png(good, (32, 32), mode="RGB")
    img = decode_image_bounded(good)
    assert img.mode == "RGB" and img.size == (32, 32)

    # Oversized byte limit
    with pytest.raises(ImageDecodeError, match="byte limit"):
        decode_image_bounded(good, max_bytes=10)

    # Oversized pixel limit
    with pytest.raises(ImageDecodeError, match="pixel limit"):
        decode_image_bounded(good, max_pixels=100)

    # Corrupted file
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not_an_image_payload")
    with pytest.raises(ImageDecodeError):
        decode_image_bounded(bad)

    # Non-opaque transparency rejected
    alpha_png = tmp_path / "alpha.png"
    _make_png(alpha_png, (32, 32), mode="RGBA")
    with pytest.raises(ImageDecodeError, match="transparency"):
        decode_image_bounded(alpha_png)

    # predict_image enforces bounded decode
    model, _ = build_model("mobilenet_v3_large", num_classes=2, pretrained=False, freeze_backbone=True)
    with pytest.raises(ImageDecodeError):
        predict_image(model, bad, transform=lambda im: torch.zeros((3, 32, 32)), idx_to_class={0: "A", 1: "B"})
