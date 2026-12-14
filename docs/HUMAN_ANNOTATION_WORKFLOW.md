# AURORA Human Annotation & Rights Resolution Workflow (Round 6)

**Scope:** Unblock eye-localization review for the owner's 5-member team without fabricating reviews, modifying frozen `localization_v1` (`11,147` records), or weakening Codex's `aurora.quality.detector.data` gate.

---

## 1. Technical vs. Medical Annotation Boundaries

- **Technical Annotation (Allowed for 5-member team):**
  - `eye_present` (`yes | no | unknown`), `eye_bbox_xyxy` (`[x0, y0, x1, y1]` enclosing visible medial-to-lateral and upper-to-lower lid boundaries), `capture_modality` (`smartphone_external_eye | other_external_eye | full_face | non_eye_photo`), `eye_closed`, `partial_crop`, `obstruction`, `glare`, and `eligibility`.
- **Medical Annotation (Out of Scope for Technical Review):**
  - Disease diagnosis (`Cataract`, `Conjunctivitis`, `Eyelid`, `Uveitis`, `Normal`) and clinical severity require qualified clinician review and are **never** inferred during technical eye-box review.

---

## 2. 400-Image Stratified Pilot Queue

Generated via `scripts/prepare_human_review_pilot.py` under `reports/localization_v1/human_review_pilot/`:

- `bbox_candidates_queue.csv` (`100` rows)
- `eye_presence_candidates_queue.csv` (`100` rows)
- `full_face_controls_queue.csv` (`100` rows)
- `non_eye_negatives_queue.csv` (`100` rows)
- `pilot_master_queue.csv` (`400` total rows, round-robin assigned across `reviewer_1`..`reviewer_5` with **20% (`80` rows) double-annotated** for independent agreement and adjudication).

### Exporting Completed Reviews to Codex JSONL

Once Muse's reviewer UI or team spreadsheets complete `review_decision` (`approve | correct | reject | uncertain`) and `reviewer_agreement`:

```bash
.venv/bin/python scripts/prepare_human_review_pilot.py \
  --export-reviewed-csv reports/localization_v1/human_review_pilot/pilot_master_queue.csv \
  --export-jsonl data/localization_prepared/v2/annotations_reviewed_v2.jsonl
```

Only `approve` and `correct` rows are exported (`annotation_method: "human_reviewed"`), keeping frozen `v1` untouched.

---

## 3. Source Rights Resolution Summary (Priority 4)

| Source | Records | Rights Resolution | Training Eligibility |
| --- | ---: | --- | --- |
| `household_objects_v4` | 1,683 | Kaggle `MIT`, original object photos (`glasses` excluded) | Cleared for non-eye negatives (`eye_present: "no"`) |
| `drowsiness_yolo_v4` | 2,526 | Roboflow `CC-BY-4.0` / Kaggle `MIT`; upstream webcam subject consent unverified & unreviewed boxes | **Quarantined** from automated training pending rights + box review |
| `mrl_eyes_v1` | 4,000 | Kaggle `CC0-1.0` repackage of VSB-TUO MRL Eyes 2018 academic dataset | **Quarantined** (`research_only_academic_provenance`, presence-only) |
| `aurora_v1_primary` + `aurora_v1_mobile` | 2,938 | Web-curated Kaggle clinical photos without documented patient consent | **Quarantined** (presence-only; no smartphone bbox) |
| `uic_periorbital_v1` | 0 | Upstream CFD + CelebAMask-HQ non-commercial / non-redistribution | **Quarantined / Excluded** |
