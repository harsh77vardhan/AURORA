# Round 4 detector and quality data readiness

The isolated checkout, the local AURORA project, and available attachment and chat indexes contained the versioned schema, existing data documentation, and teammate disease candidate manifests. A Muse delivery with a matching set of image bytes, row-level annotations, provenance and permission records was unavailable for verification. The reported 360 degradations from 60 originals and 300 blinded review images are leads. Without the package, usable, excluded and uncertain authentic sample counts are unknown. The Phase 4.4 integration plan also references Muse's external candidate commit `89065fd`, which was unavailable in the inspected repository. No unverified images were used for training.

| Source or artifact | Readiness |
| --- | --- |
| Reported synthetic degradation package | Unavailable to verify. Requires images, checksums, recipe and parent links. Use as technical defect supervision only. |
| Reported blinded review set | Unavailable to verify. Requires review results, target-selection rules, agreement and subject/duplicate grouping. |
| UIC periorbital crops | Excluded from this run. Image rights from the underlying sources remain unresolved and pre-cropped masks cannot cover smartphone framing or hard negatives. |
| Dedicated smartphone boxes and hard negatives | Unavailable to verify. Full-face, closed-eye, partial, obstructed, lighting and angle strata need review. |
| Phase 4.4 disease manifests | Available for studying confounding and split structure. They lack the reviewed box/visibility labels for detector training. |

See the [Muse annotation and mask handoff](EYE_LOCALIZATION_DATA.md) for format conversion, UIC provenance, bounding-box rules and a complete record.

## Audit an incoming package

Run from the repository root with PyTorch, TorchVision, and JSON Schema support installed. The audit runs offline. It validates the full schema, then checks oriented image dimensions, SHA-256 and split groups. A mask box requires reviewed foreground IDs on an already aligned indexed mask. Empty masks yield no box. Unknown or insufficiently reviewed evidence is held.

~~~bash
python -m pip install jsonschema
python scripts/run_eye_detector_pilot.py --manifest /path/annotations.jsonl \
  --images /path/images --sources /path/sources.json > readiness.json
~~~

The source registry is keyed by `source_id`. Each entry carries the matching `license_id`, an HTTPS `terms_url`, a traceable `review_reference`, and explicit boolean `local_research_allowed` and `cloud_processing_allowed` fields. Record terms, consent where required, derivative use, rights holder, dataset version, and any checkpoint redistribution limits in the review evidence. The importer checks these fields and their approved scope. Reading a supplied review record cannot independently establish legal permission.

The audit distinguishes usable, excluded, uncertain and unavailable rows and summarizes targets, sources and defect coverage by split. For non-eye controls, a reviewed duplicate or scene family may supply the grouping ID when there is no subject. It refuses invalid JSONL, conflicting identities and group/lineage leaks. Before starting a pilot, independently check near-duplicate and patient coverage, diverse real device/lighting/angle conditions, hard negatives, and held-out capture cohorts. The minimum count checks are a workflow floor. Review diversity and sufficient sample size separately. The notebook requires deliberate approval of the audited manifest digest before training. [Optional pilot notebook](../notebooks/round_4_detector_pilot.ipynb)
