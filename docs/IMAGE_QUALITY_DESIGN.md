# Experimental image quality foundation

Base: 992ab9b6b86b306902f8815e91077aad80203f40. Isolated from baseline and frontend. No new dependencies beyond existing Pillow, NumPy and PyYAML.

## Flow

Bounded file read and decode -> detector interface -> validated eye bounding box -> grayscale measurements -> provisional eligibility -> feedback.

Default detector is explicitly unavailable. Valid files therefore return UNCERTAIN, not ACCEPT, even if sharp. Invalid inputs return REJECT. An injected detector may return not_eye (REJECT), or establish a region for RETAKE/ACCEPT evaluation. ACCEPT is experimental software behavior only, not a clinical claim. Never interpret eligibility as low disease risk. Urgent symptoms must bypass image capture in a future clinically reviewed triage system.

Measurements: original dimensions, analysis dimensions, mean grayscale intensity, intensity standard deviation, variance of a discrete Laplacian, dark/bright pixel fractions. Measurements are taken on a bounded thumbnail without upscaling; thresholds are provisional and scale/device dependent. Whole-image measurements are diagnostic hints, not proof of eye quality. Glare, motion-vs-defocus blur, occlusion and true clinical visibility are not reliably assessed. A future detector must be validated on close-up eye-only photos, not only full faces.

## CLI

`python scripts/check_image_quality.py path/to/photo.jpg --config configs/quality_config.yaml`

`PYTHONPATH=src python -m unittest discover -s tests -p test_image_quality.py -v`

Use the repository virtual environment and editable install. JSON includes status, eye_status, measurements, problems, instructions, uncertainty, processing_ms and provisional. No photos are written or uploaded. Timing includes decoding and detector invocation. No benchmark has been run in the target environment.

## Dataset contract for Muse

CSV columns: image_id, source_id, source_url, license_id, sha256, patient_group, duplicate_group, parent_image_id, synthetic, capture_modality, device_group, width, height, eye_present, eye_bbox_xyxy, visibility, quality_grade, blur_type, exposure_issue, glare, obstruction, partial_crop, eligibility, annotation_method, reviewer_role, reviewer_agreement, disease_label, disease_label_provenance, split.

Use unknown rather than inventing missing labels. eye_present: yes/no/unknown; visibility: adequate/inadequate/unknown; quality_grade: high/medium/low/unknown; eligibility: usable/unusable/uncertain. Defects are independent multilabel fields yes/no/unknown; blur_type none/motion/defocus/mixed/unknown. Bounding box is optional pixel coordinates after EXIF orientation, not guessed. Disease labels are separate from quality and never inferred from quality. Preserve natural disease appearances; obtain qualified review of eligibility for specific intended screening tasks.

Collect authentic usable and unusable external-eye images, sharp non-eye negatives, unsupported modalities, varied cameras, lighting, skin tones, crops and visible abnormalities. Synthetic degradations are labelled and grouped with parents. Do not commit photos or identifiers. Approximately 70/15/15 grouped train/validation/internal test, plus a locked independent source/device evaluation set. Keep patient, duplicate and parent groups together across collections; document missing grouping metadata. External evaluation is not used for threshold tuning.

## Future model

Compare heuristics, a lightweight pretrained CNN and hybrid routing on a validation set. Train eye/non-eye detection and quality/visibility tasks with reliable labels; evaluate false accepts of unusable/non-eye inputs, false retakes of usable eyes, abstention, per-defect and subgroup performance, and CPU latency. Freeze operating thresholds before independent evaluation. No clinically validated thresholds or trained detector exist in this branch.
