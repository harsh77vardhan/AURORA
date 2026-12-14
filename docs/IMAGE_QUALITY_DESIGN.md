# Experimental image quality assessment

Phase 6.1 is an offline research gate for external anterior-eye photographs. It runs on CPU and returns provisional capture feedback. Screening eligibility, detector evidence, visibility and disease risk are independent.

## Input and decisions

The decoder reads at most the configured byte limit plus one and checks the pixel limit before normalizing the raster. It accepts still JPEG, PNG and WebP by file signature, verifies the container, applies EXIF orientation, and returns RGB. Images with actual transparency or multiple frames are rejected. Fully opaque alpha channels are allowed. The versioned YAML can override the heuristic thresholds and rejects malformed documents, duplicates, unknown keys and out-of-range values.

The pipeline measures the full image, validates the detector response, then checks the proposed eye region when present. The default detector returns `unavailable`. The opt-in OpenCV adapter returns `unavailable` for missing, unverified or unloadable weights, and `uncertain` for zero or multiple candidates or an inference failure. It returns `eye_detected` for a single valid candidate. A candidate may be a false localization. The interface supports `not_eye` from a detector with evidence of absence. Haar absence of a match yields `uncertain`.

| Result | Behavior |
| --- | --- |
| `REJECT` | File validation failed or an injected detector explicitly returned `not_eye`. |
| `UNCERTAIN` | Eye presence or visibility remains unestablished. Whole-image measurements can give capture hints. |
| `RETAKE` | A candidate region failed one or more provisional resolution, exposure, contrast or sharpness checks. |
| `ACCEPT` | Available only in an explicit synthetic research demonstration when the mock visibility and heuristic checks pass. The normal checker and versioned backend entry points withhold this outcome even if an adapter claims visibility. |

The optional `eye_bbox` uses half-open integer `[left, top, right, bottom]` bounds in the original-resolution EXIF-oriented image. Resized detector bounds are mapped outward using each axis's actual scale. The JSON `visibility` field remains `unknown` with the experimental detector. Detector scores are uncalibrated and are omitted.

## Provisional measurements

Whole-image and eye-region statistics use bounded grayscale thumbnails. Reported values include original and analysis dimensions, mean intensity, intensity standard deviation, discrete Laplacian variance, and dark (≤15) and bright (≥240) pixel fractions. The basic region checks use the same provisional thresholds. Their scale and camera dependence need calibration.

Candidate-region signals are included for comparison with human annotations. They do not drive the eligibility decision.

| Question | Signal | Limitation |
| --- | --- | --- |
| Is the visible area plausibly cropped? | Candidate border margin in full-resolution pixels and fraction of image covered | Bounding-box proximity and scale require an accurate localization. They cannot establish anatomical completeness. |
| Is the eye closed or obstructed? | Vertical spread of edge energy and fraction of low-texture tiles | These describe layout and local detail. Eyelashes, iris texture, eyelid anatomy, occluders, lighting and blur can produce similar values. Closure and obstruction remain unknown. |
| Is there concentrated glare? | Peak fraction of grayscale pixels ≥250 across a 3×3 grid | Small normal glints, sclera, ocular appearances and lighting can increase saturation. A glare label requires evidence that glare obscures relevant detail. |
| Is blur directional or broadly distributed? | Signed axis imbalance in squared gradients, overall gradient energy and Laplacian variance | Axis-aligned details and texture can mimic a motion or defocus pattern. Blur mechanism remains unknown. |
| Is exposure or focus uneven? | Brightest and darkest tile means with region exposure and sharpness measurements | These are relative capture signals affected by anatomy, illumination and thumbnail scale. |

## CLI and verification

With the repository installed, use:

~~~bash
python scripts/check_image_quality.py path/to/photo.jpg --config configs/quality_config.yaml
python scripts/check_image_quality.py path/to/photo.jpg --experimental-eye-model /path/to/haarcascade_eye.xml
PYTHONPATH=src python -m unittest discover -s tests -p 'test_image_quality*.py' -v
~~~

The JSON includes the provisional result, eye status, candidate box, visibility, capture measurements, problems, instructions, uncertainty and elapsed processing milliseconds. Processing time includes file I/O, decoding, measurements and detector invocation. Model initialization is measured separately. Image assessment reads local inputs and emits JSON without saving images. See the [detector research and model instructions](IMAGE_QUALITY_RESEARCH.md) and [representative checks and CPU benchmark](IMAGE_QUALITY_PHASE_6_1_EVIDENCE.md).

## Dataset contract for Muse

Use one JSON object per image in `quality_annotations.jsonl` and validate each row with the [version 1 JSON Schema](IMAGE_QUALITY_ANNOTATION.schema.json). The previous CSV field names carry over where possible. Export booleans as JSON booleans, a whole-number bounding box as an array, empty grouping IDs as `null`, and pending split assignments as `unassigned`. Keep independently sourced disease labels and their provenance in a separate manifest keyed by `image_id`.

### Labels and provenance

- **Eye presence and visibility.** An identifiable closed or partly visible eye can be present. For one target eye, mark visibility as `adequate`, `inadequate`, or `unknown` using the versioned capture-task rubric. When two eyes are visible, apply the rubric's target selection rule and use `null` for the box if the target remains ambiguous. A known target box uses `[left, top, right, bottom]` integer pixel edges on the EXIF-oriented original, with right and bottom exclusive. Check `0 <= left < right <= width` and `0 <= top < bottom <= height` against the decoded image.
- **Defects.** Label glare, obstruction, partial crop and closure independently with `yes`, `no`, or `unknown`. Label glare when a reflection obscures relevant detail. Record ordinary corneal glints as part of the image appearance. Record blur cause as `unspecified` when blur is visible and its mechanism is ambiguous. Use `unspecified` for exposure when the defect is known and its direction is unavailable. Annotate local eye visibility and exposure by visual review. Preserve natural anatomical and ocular appearances in both usable and unusable examples.
- **Grade and eligibility.** Record photographic quality grade and task-specific eligibility independently. Use `uncertain` when evidence or review is insufficient. Have a qualified reviewer set or adjudicate eligibility against a named, versioned capture-task rubric. Record the guideline version, annotation method, reviewer role and agreement. Keep original disagreements in the review log and mark unresolved eligibility as `uncertain`.
- **Source and lineage.** Record a stable source ID, source URL, license record, original file SHA-256, oriented dimensions and device group where known. Use pseudonymous patient and duplicate groups where available. Mark every generated or deliberately degraded or cropped derivative `synthetic`, record the versioned recipe and link derivatives to `parent_image_id`. Standalone generated examples may have a null parent. The schema covers decoded images. Keep unreadable byte streams in the format-validation fixture manifest.

### Handoff requirements

1. Deliver the annotation manifest, source and license registry, versioned annotation rubric, review log, and split summary with counts by source, device, capture modality, defect, grade, eligibility and synthetic status. Record rights for research use and any redistribution restrictions. Keep source photographs and identifying metadata outside Git.
2. Include authentic usable one-eye smartphone photos and authentic failures across blur, exposure, glare, obstruction, closure and crop. Add full faces, sharp non-eye negatives and out-of-domain imaging examples. Cover varied phone models, resolutions, skin tones, lighting, capture angles and visible ocular appearances. Report missing metadata and use a second reviewer for ambiguous or high-consequence cases. Put controlled synthetic degradations in their own report stratum.
3. Before splitting, audit image IDs, duplicate hashes, crop and near-duplicate matches, parent links and box bounds. Merge linked patient, duplicate and derivative families into connected groups, including overlaps across sources. Target about 70% training, 15% validation and 15% internal test by group. Reserve independent, licensed authentic captures by source and device for a locked external test. Exclude records with unverifiable group independence from the locked evaluation and report the gap. Keep all derivatives with their parent and assign training augmentation after the split.
4. Provide the owner with the validated schema-shaped manifest and audit summary. Record any unrepresented scenario and its count explicitly. Full-dataset acquisition remains with Muse.

JSON Schema checks individual record structure and enums. Supplement it with image/manifest checks for geometry, stable ID uniqueness, correct hashes, parent existence and split leakage.

## Future model

See the [learned image quality evaluation plan](IMAGE_QUALITY_LEARNED_MODEL_PLAN.md) for comparison baselines, validation gates, calibration, and deployment measurements.

## Phase 6.2 dedicated detector

The shared-feature experimental detector uses the same EyeDetector interface and EXIF-oriented box convention. The [experiment report](EYE_LOCALIZATION_EXPERIMENT.md) covers its checkpoint option, routing, results and validation requirements. See the [Muse conversion specification](EYE_LOCALIZATION_DATA.md) for the model's use of the version 1 JSONL contract.

## Round 4 research integration

The detector pilot checks annotation schema and source permissions before training. The optional learned quality predictor adds scoped measurements while the existing gate retains authority over retake and eligibility decisions. [Evaluation and CPU evidence](ROUND_4_AI_EVALUATION.md) · [Dataset readiness and pilot prerequisites](ROUND_4_DATA_READINESS.md) · [Backend capture contract](ROUND_4_CAPTURE_INTEGRATION.md)
