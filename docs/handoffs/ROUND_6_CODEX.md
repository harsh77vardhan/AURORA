# Round 6 human-reviewed detector handoff

**January 3, 2027 deadline.** The capture-only fallback is ready on the AI branch. A real detector pilot still awaits an approved review release. The only materialized local detector export found is the 11,147-row Round 5 v1 package at `/home/harsh/Documents/AURORA/data/localization_prepared/v1`, manifest SHA-256 `df6e4e51bc3ad19a4dba946e9bd66f933659223c7520e1bec1743ffea161b6a8`. PR #7 is still at `65f8117`. Its imported labels have unknown reviewer agreement. The review CSVs support spot checking. They do not supply the corrected v1 records or an approved human review release. This round produced no real detector measurements or checkpoint.

## What makes a small pilot defensible

| Input | Minimum for an exploratory run |
| --- | --- |
| Eye targets | Authentic external RGB with reviewed presence. Each train and validation split needs smartphone single-eye photos with a reviewed box around the visible designated eye. Include sharp and difficult examples where available. |
| Non-eye controls | Explicitly reviewed eye-absent smartphone scenes from the same capture protocol as positives. Include likely confusers such as round objects, eyelashes or brows without an eye, and partial faces without an eye when the reviewer can confirm absence. Ambiguous presence stays unknown. |
| Full faces | Keep recognizable faces as presence-positive. For the single-eye capture contract, label full-face control rows `localizable=no` with a null box even when both eyes are clear. Keep separate protocol-specific target selection out of this pilot. |
| Partial or obstructed eyes | Mark each condition separately. A recognizable eye can stay presence-positive. Use `localizable=yes` only for a reproducible visible target box, `no` for a reviewed absence of any usable designated target, and `unknown` when the reviewer cannot decide. An unknown target contributes no loss. |
| Coordinate rules | Oriented original pixels, half-open `[left, top, right, bottom]`, positive area and within bounds. Bound visible eye anatomy using identifiable corners and lid margins. Clip to the raster when partial, with no invented hidden structure. Correct inconsistent source boxes before export. |
| Review and subjects | A rubric-trained reviewer can confirm clear train examples. Validation and test require two initial reviewers agreeing, or a distinct adjudicator resolving disagreement. Use pseudonymous IDs, traceable evidence, and a subject or recording group for eye images. Use a reviewed scene or duplicate family for non-eye controls. Keep all same-subject, paired-eye, repeat-frame, duplicate and derivative families together. |
| Matched validation | Primary validation and holdouts use smartphone RGB. Each acquisition cohort used for primary positives or negatives must contain both classes. Use device, protocol, framing and environment to label a cohort. Keep patient or scene identity in the separate group fields. Review coverage across hardware, illumination, angles, closure and obstruction. |
| Rights | Record original image source, terms, permission evidence and intended local/cloud scope. Resolve subject consent and source-specific reuse requirements before consuming a row. Review any separate rights for redistribution or derived artifacts. |

The minimum is defined by supervision and evaluability. Both presence classes, a positive localization target and explicit negative localizability controls must exist across independently grouped train and validation cohorts. The preflight gates these conditions without a fixed row count. A slim pilot checks whether the pipeline learns on its reviewed support. Reliable evaluation requires larger independent cohorts, representative variation, prespecified uncertainty bounds, and adequate per-stratum denominators. Collect missing strata and report coverage before making claims. Record validation findings before opening independent test results.

## Muse and Antigravity export contract

Keep the [v1 JSONL annotations](../IMAGE_QUALITY_ANNOTATION.schema.json), flat image directory and the [source registry](../ROUND_4_DATA_READINESS.md) from Round 4. Add a separate `reviews.json` indexed by exact `image_id`. This preserves the v1 image export and binds corrections to the specific released manifest and source approval file. Use `annotation_method=manual` for new annotations or `mixed` for human-confirmed or corrected imports. Put the corrected box in v1 JSONL. Regenerate the review release whenever annotations, rights evidence or group assignments change. Store source terms and review records in the approved workspace.

Example shape with placeholders:

~~~json
{
  "schema_version": 1,
  "manifest_sha256": "<sha256 of annotations.jsonl>",
  "source_registry_sha256": "<sha256 of sources.json>",
  "group_audit_reference": "<subject, recording and near-duplicate audit record>",
  "records": {
    "example-phone-001.jpg": {
      "image_sha256": "<sha256 of the exact encoded file>",
      "review_reference": "<review job and guideline reference>",
      "decision": "agreed",
      "reviewer_ids": ["reviewer-a", "reviewer-b"],
      "capture_protocol": "smartphone_rgb",
      "capture_cohort": "phone-a-indoor-diffuse-light",
      "localizable": "yes"
    }
  }
}
~~~

`decision` must match v1 `reviewer_agreement`. An adjudicated row adds a distinct `adjudicator_id` alongside the two initial reviewer IDs. The package gate reports rejected counts and example row IDs with reasons. Missing review evidence, unresolved disagreement, mismatched digests, unauthorized scope and unknown presence are held. The loader masks authentic annotations without approved review targets. For reviewed known presence, localizability can remain masked. Exact group and hash checks supplement the reviewed cross-source near-duplicate and patient audit. A hash confirms integrity and provenance pointers support review. The human team establishes actual rights and group independence.

~~~sh
python scripts/run_eye_detector_pilot.py --manifest /path/annotations.jsonl \
  --images /path/images --sources /path/sources.json --reviews /path/reviews.json
~~~

Once the review and rights evidence passes, repeat the command with a fresh `--checkpoint` path, `--approved-manifest-sha256`, `--approved-review-sha256`, `--seed 42 --epochs 5 --seconds 1800`. Begin with the built-in forward/backward throughput check on up to eight eligible images and the existing MobileNetV3-Small architecture. Use random initialization as the first reference. Compare frozen pretrained weights on the same approved split only after supplying the pinned weight SHA-256 and independent rights review reference. The runner saves training/configuration and review provenance, validation loss and best-epoch validation metrics. Compare loss, precision, recall, F1, false positives, IoU, localization recall, abstention and source results on validation. [Runnable pilot notebook](../../notebooks/round_4_detector_pilot.ipynb)

## Locked evaluation and capture API

Use [the holdout runner](../../scripts/evaluate_eye_detector_holdout.py) with the approved checkpoint, frozen hashes and review release. A separately delivered `external_test` package also requires the exact frozen development manifest and a cross-release isolation review reference for subject, recording and near-duplicate overlap. The runner checks record groups and exact file hashes across the two releases before scoring. Keep external ranks, thresholds and calibration untouched until the run is frozen. Representative independent smartphone coverage has not been delivered.

Antigravity can continue using [capture API v1](../ROUND_4_CAPTURE_INTEGRATION.md) from encoded bytes or already-decoded, oriented RGB. The envelope, model metadata, status codes and `screening_authorized=false` stay stable. The `measurements` dictionary adds scoped `luma_percentiles`, `sharpness_sample_count`, and `technical_checks`. The optional region diagnostic is `experimental_signals.contrast_normalized_sharpness`. A regional contrast-normalized sharpness statistic is diagnostic only. The heuristic now prioritizes exposure guidance when blur checks cannot be interpreted confidently, reports useful whole-image hints for invalid localization, rejects animated inputs consistently and withholds pointless retake guidance on clear images when a detector is unavailable. Learned scores remain advisory. An independently trusted approval record is still required before using a future research checkpoint. There is no new model path or SHA-256 to hand off.

## Verification

The filtered feature-branch CPU suite ran 125 tests with 123 passes and two optional skips. The three inherited disease-optimization smoke tests were excluded. The real v1 audit returned zero usable rows, and a checkpoint command failed before optimization because it lacked a human review release. A direct screening-service check on Antigravity's local `f58e449` integration verified that neither an injected visibility claim nor a fabricated `ACCEPT` with false authorization invokes a disease-adapter spy. The AI gate remains capture-only. Ruff and Git diff checks passed.

[Focused disease research readiness comparison](../ROUND_6_DISEASE_READINESS.md) · [Round 5 evidence and January 3 milestones](ROUND_5_CODEX.md)
