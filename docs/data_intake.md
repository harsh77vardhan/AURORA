# Scope note

For the completed public-only research workflow, use [public_data_pipeline.md](public_data_pipeline.md). The stricter review workflow below remains available for future clinical labeling; it is not a prerequisite for public research-data preparation.

# Data intake and review

This phase covers source discovery, provenance, technical image audit and preparation for clinical review. Data expansion is complete only when actual new images, rights, labels and independent evaluation groups have been reviewed. Downloading a dataset or passing decoding checks does not complete those requirements.

## Current delivery

- `configs/data_sources.json`: versioned source decisions and access status.
- `scripts/audit_incoming_data.py`: standalone Pillow audit without PyTorch or Kaggle credentials.
- `tests/test_intake_audit.py`: synthetic regression cases for the audit.
- `docs/healthy_eye_data_audit.md`: source evidence and unsent data access inquiry.
- `reports/primary_intake_summary.json`: actual independent machine audit of the original Kaggle archive, not a test fixture.
- `docs/data_phase_status.md`: completed work and remaining dependencies.

## Run after obtaining images

Keep unmodified extracted images in `data/incoming/SOURCE_ID/`. This directory and private review reports are ignored by Git. Do not commit participants' identities or images to this public repository.

```bash
python -m pip install 'pillow>=10.0.0'
python scripts/audit_incoming_data.py \
  --incoming data/incoming/mendeley_blepharitis_v1 \
  --source-id mendeley_blepharitis_v1 \
  --output reports/intake/blepharitis_initial \
  --reference data/processed/clean
```

Omit `--reference` only if no existing data is available; the summary explicitly marks the comparison incomplete. Add further reference roots by repeating `--reference`. The audit uses a four-band index for Hamming distance 0–3, followed by exact distance checks. Reference overlap is reported separately from within-incoming matches.

The tool leaves original images intact and produces:

| File | Purpose |
| --- | --- |
| `manifest.csv` | Image checksum, dimensions, brightness/contrast measurements, folder-derived candidate label and outstanding review blockers |
| `duplicate_pairs.csv` | Exact and flip-aware dHash candidates, including overlap with reference datasets |
| `review.csv` | Review fields linked to the original path and checksum |
| `summary.json` | Counts and descriptive quality/source evidence; never a clinical approval |

Decoding failures are listed with an error category. Suspected duplicates remain review candidates; dHash can match different images, particularly low-texture images. File suffixes select supported formats. Non-image files are not classified. No automatic sharpness, pixel size or brightness cutoff deletes images.

## Review workflow

1. A dataset steward verifies usage terms and records the evidence. `publisher_license_verified` records the publisher's statement; use `verified` only after the actual intended use and provenance have been reviewed. Record that evidence per image in `permission_reference`.
2. A reviewer confirms `modality=external_eye`. Other modalities remain blocked.
3. An ophthalmology reviewer supplies `clinical_label`, a scoped `label_definition`, `label_provenance`, `reviewer_id`, and `review_status=clinician_verified`. Folder names are retained as `candidate_label`, never copied into a confirmed label automatically.
4. Record quality independently as `usable_low`, `usable_medium`, `usable_high`, `unusable`, or leave pending. Add a reason. For disease learning keep all usable grades; keep unusable images separately for the future quality gate.
5. Record the real deidentified participant key in `participant_id` and laterality in `eye_side` where provided. Missing identities remain missing. Keep both eyes and repeated photos of a participant in one future split.
6. Resolve duplicate candidates through visual review, preserving exclusion decisions and original checksums. This conservative first version keeps all matched rows blocked; it does not support silently overriding duplicates.
7. Save the completed review sheet separately and re-audit to a new report directory:

```bash
python scripts/audit_incoming_data.py \
  --incoming data/incoming/mendeley_blepharitis_v1 \
  --source-id mendeley_blepharitis_v1 \
  --reviews reports/intake/blepharitis_initial/review.csv \
  --output reports/intake/blepharitis_reviewed \
  --reference data/processed/clean
```

Stale checksums, unknown review rows and duplicate review keys fail rather than silently accepting a changed image. Previous reports cannot be overwritten. The summary's `review_complete_images` counts supplied field completeness only; it cannot authenticate a clinical reviewer. `training_ready` remains false because this tool does not implement cohort approval or splitting.

## Before model development

Compare healthy and abnormal images within sources, devices, quality bands and framing where possible. Only adding sharp healthy eyes from a new source is insufficient. Build a participant-grouped split with a reserved real-phone evaluation cohort, then verify both exact/perceptual overlap and patient independence. If patient information is unavailable, document the limitation and use source-held-out stress tests; do not claim patient-independent performance.

## Run regression checks

```bash
python -m unittest discover -s tests -p test_intake_audit.py -v
```

These fixtures validate software behavior. They provide no evidence of clinical accuracy. Existing preprocessing tests require prepared original data and PyTorch and are separate from this standalone intake check.

## Completed public overlap audit

See [the measured reliability and overlap report](../reports/overlap_audit/v1/README.md). The CLI accepts both `configs/data_sources.json` (`source_id`) and `configs/public_data.json` (`id`). Full local audit evidence stays under the ignored `reports/intake/` path; committed summaries include evidence hashes.
