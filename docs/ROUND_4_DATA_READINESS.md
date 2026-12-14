# Round 4 detector and quality data readiness

The isolated checkout, the local AURORA project, and available attachment and chat indexes contained the versioned schema, existing data documentation, and teammate disease candidate manifests. Antigravity now owns this delivery. A detector-ready package with a matching set of image bytes, row-level annotations, provenance and permission records was unavailable for verification. The reported 360 degradations from 60 originals and 300 blinded review images are leads. Without the package, usable, excluded and uncertain authentic sample counts are unknown. The Phase 4.4 integration plan also references Muse's external candidate commit `89065fd`, which was unavailable in the inspected repository. No unverified images were used for training.

| Source or artifact | Readiness |
| --- | --- |
| Reported synthetic degradation package | Unavailable to verify. Requires images, checksums, recipe and parent links. Use explicit transformations as technical defect supervision. |
| Reported blinded review set | Unavailable to verify. Requires review results, target-selection rules, agreement and subject/duplicate grouping. |
| UIC periorbital crops | Excluded from this run. Image rights from the underlying sources remain unresolved and pre-cropped masks cannot cover smartphone framing or hard negatives. |
| Dedicated smartphone boxes and hard negatives | Unavailable to verify. Full-face, closed-eye, partial, obstructed, lighting and angle strata need review. |
| Phase 4.4 disease manifests | Available for studying confounding and split structure. They lack the reviewed box/visibility labels for detector training. |

See the [Muse annotation and mask handoff](EYE_LOCALIZATION_DATA.md) for format conversion, UIC provenance, bounding-box rules and a complete record.

## Local evidence and usable scope

The local public-v1 materialization exists. All 2,951 prepared file paths matched the reproduced manifest. A deterministic sample of 12 files, stratified by source and train/validation/test, passed bounded decoding, oriented dimensions and normalized pixel SHA-256 checks. There are 874 primary and 2,077 mobile canonical rows. Their publisher-stated terms support reviewing provenance and using individually cleared rows for local technical decoding and annotation exercises. Preserve original CC BY attribution where mobile rows overlap the primary source. The uploader statements leave individual web-image rights unresolved. All 2,951 canonical rows lack patient IDs. Neither prepared nor tracked manifests establish eye presence, boxes, target visibility, capture modality or an independent validation cohort. Treat the materialized images as an annotation candidate pool. The sharp negative and close-up sources in the Phase 6.1 feasibility report can serve as licensed development examples within their listed terms after acquisition and checksum verification. This small collection cannot support a real training or validation claim. [Public-data card](public_data_card.md) · [Phase 6.1 licensed examples](IMAGE_QUALITY_PHASE_6_1_EVIDENCE.md)

## Audit an incoming package

Run from the repository root with PyTorch, TorchVision, and JSON Schema support installed. The audit runs offline. It validates the full schema, then checks oriented image dimensions, SHA-256 and split groups. A mask box requires reviewed foreground IDs on an already aligned indexed mask. Empty masks yield no box. Unknown or insufficiently reviewed evidence is held.

~~~bash
python -m pip install jsonschema
python scripts/run_eye_detector_pilot.py --manifest /path/annotations.jsonl \
  --images /path/images --sources /path/sources.json > readiness.json
~~~

Antigravity can include a separate JSON array of reviewed hard-negative image IDs and pass it with `--hard-negatives`. Only explicit non-eye rows qualify. Training may upweight those rows with `--hard-negative-weight` between 1 and 4. Validation remains unweighted and reports a separate hard-negative stratum. Keep full-face and other ambiguous positive-eye images as controls, with no target box unless the reviewed capture task designates one. The utility `orient_reviewed_box` converts reviewed stored-raster pixel edges or COCO boxes using EXIF orientations 1–8. The existing mask conversion produces no box for empty foreground. Keep unknown annotations unknown.

The source registry is keyed by `source_id`. Each entry carries the matching `license_id`, an HTTPS `terms_url`, a traceable `review_reference`, and explicit boolean `local_research_allowed` and `cloud_processing_allowed` fields. Record terms, consent where required, derivative use, rights holder, dataset version, and any checkpoint redistribution limits in the review evidence. The importer checks these fields and their approved scope. Reading a supplied review record cannot independently establish legal permission.

The audit distinguishes usable, excluded, uncertain and unavailable rows and summarizes targets, sources and defect coverage by split. For non-eye controls, a reviewed duplicate or scene family may supply the grouping ID when there is no subject. It refuses invalid JSONL, conflicting identities and group/lineage leaks. Before starting a pilot, independently check near-duplicate and patient coverage, diverse real device/lighting/angle conditions, hard negatives, and held-out capture cohorts. The minimum count checks are a workflow floor. Review diversity and sufficient sample size separately. The notebook requires deliberate approval of the audited manifest digest before training. [Optional pilot notebook](../notebooks/round_4_detector_pilot.ipynb)
