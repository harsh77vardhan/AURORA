# Detector data handoff for Muse

Use the [version 1 quality annotation schema](IMAGE_QUALITY_ANNOTATION.schema.json) for capture labels and provenance. The detector task is single-eye localization and eye presence in external smartphone photos. A visible eye supplies an anatomy label. Medical diagnosis and health status are outside this annotation task. Keep quality, visibility, and screening eligibility fields available under the [quality rubric](IMAGE_QUALITY_DESIGN.md#dataset-contract-for-muse).

## Capture and labeling requirements

| Capture | `eye_present` | `eye_bbox_xyxy` and review |
| --- | --- | --- |
| Authentic smartphone close-up, single identifiable eye | `yes` | Required where the target region is identifiable. Cover horizontal and vertical phone framing, near and loose close-ups, oblique views, varied illumination, eyewear, and varied skin and ocular appearance. |
| Sharp non-eye photograph | `no` | `null`. Include common objects, fabrics, pets and hard negatives such as glossy circles, patterns resembling lashes, brows alone, and face fragments that contain no eye. Match capture devices, resolutions, backgrounds and exposure where feasible. |
| Full-face control with two candidates and no selected target | `yes` | `null` and `capture_modality: "full_face"`. This is known eye presence with no unique close-up target. Keep these controls distinct in the report. |
| Partial-eye photograph | `yes` if identifiable, otherwise `unknown` | Set `partial_crop` to `yes`. Clip the box to the visible target region and the frame when both can be established. Use `null` if target extent is unresolved. |
| Closed or obstructed eye | `yes` if identifiable, otherwise `unknown` | Label closure and obstruction independently using `eye_closed` and `obstruction`. A reproducible region can have a box even when visible anterior detail is inadequate. Use `null` if the recognizable target cannot be bounded. |
| Unsupported imaging | Record any identifiable eye truth | Keep a separate modality stratum. Decodable fundus or slit-lamp images should not be used as known non-eye negatives merely because their modality is unsupported. Undecodable files belong in a format test manifest. |

A box encloses the external eye region across the visible medial-to-lateral and upper-to-lower lid boundaries. Clip on a partial crop or obstruction when a reviewer can confidently identify the remaining region. Eyelashes and eyebrows outside the target, inferred hidden structure, and arbitrary photographic context should be excluded. For a recognizable closed eye, reviewers may outline the visible closed-lid region between its identifiable corners. Measure reviewer agreement on difficult cases. Use `eye_present: "unknown"` for unresolved presence and `eye_bbox_xyxy: null` for unresolved location. Record disagreements rather than guessing.

The experimental loader supervises presence as 0 or 1 on known rows. A valid target box supervises localization and box regression. A known non-eye image or full-face control with no selected target is a negative for the localization head. Other known-eye rows with missing boxes have unknown localizability. Unknown labels and rows with recorded disagreement are masked where applicable. Early feasibility metrics should include the full-face, partial, obstructed and closed strata individually.

## Input format and grouping

- Deliver one manifest covering the training, validation, and optional test splits. Each UTF-8 JSONL line is a complete v1 object. Use `image_id` as a stable, case-insensitively unique flat JPEG, PNG or WebP filename, such as `phone-a-0021.jpg`. Map external IDs to these filenames in the conversion log. Store the files in one local image directory. The detector loader resolves each filename under that directory, verifies SHA-256 over the encoded bytes, then checks the decoded dimensions after EXIF orientation. It shares the quality gate's current 10,000,000-byte and 16,000,000-pixel bounds.
- Record an absolute `source_url`, stable `source_id` and a `license_id` resolved in the source registry. Include source release identifiers, acquisition date, provenance, terms for local research and cloud processing, redistribution rights, and any separate restrictions on model assets. A locally recorded hash certifies content integrity only. License and consent review stays in the source registry.
- Assign globally unique, pseudonymous `patient_group` and `duplicate_group` IDs. Link both eyes, repeat frames, alternate views, exact/near duplicates, and crops or resizes that can reveal the same subject. Assign every connected family to one split and document overlaps across sources. Derivatives use `parent_image_id`, `synthetic: true` and a versioned `synthetic_method`. An entirely generated standalone fixture can use a null parent.
- Preserve device and capture-source IDs and make the locked external test independent by source and device where feasible. Keep generated data out of that test. The loader checks supplied patient and duplicate tokens, exact hashes, and derivative links in the full manifest. Check source/site independence, unknown patient groups and missed near duplicates in the dataset audit. Count each uncertainty and keep examples with unverifiable group independence out of the locked evaluation.

### Conversion specification

1. Preserve each acquired original. Record its source ID, identity/group mapping, original file digest, format, source annotation convention and EXIF orientation in the conversion log. If you materialize an oriented copy, remove the applied orientation tag, record the new file digest and link it to the parent. The manifest dimensions and box always refer to the **oriented** local file.
2. Convert source boxes to half-open pixel edges on their reference raster. A COCO box `[x, y, width, height]` gives `[x, y, x+width, y+height]`. For normalized center-based YOLO, multiply horizontal center/width by source width and vertical center/height by source height, then subtract or add half the corresponding extent. For inclusive pixel-index maxima, add one to right and bottom before any geometric transform. Verify the actual source convention and coordinate space.
3. If source labels refer to the unrotated stored raster, transform all four corners through the same EXIF operation used by the image decoder. For original width `W`, height `H` and pixel edges `(x, y)`, orientations 1–8 map to `(x,y)`, `(W-x,y)`, `(W-x,H-y)`, `(x,H-y)`, `(y,x)`, `(H-y,x)`, `(H-y,W-x)`, and `(y,W-x)`. Orientations 5–8 swap dimensions. Skip this transformation if the source labels already use the oriented raster.
4. Take min/max across transformed corners, round left/top down and right/bottom up, then clip to `[0, W_oriented] × [0, H_oriented]`. Require nonzero area and visual review for converted masks or ambiguous targets. A raw 1200 × 900 photo at EXIF orientation 6 with COCO `[100, 200, 500, 300]` becomes oriented 900 × 1200 with box `[400, 100, 700, 600]`.
5. Retain optional masks in a separate local sidecar keyed by `image_id` to preserve v1 schema compatibility. Use one indexed PNG per image in oriented original dimensions, with a hashed mask asset, a versioned class dictionary and source/license provenance. For an AURORA import, reserve 0 for background, 1 iris, 2 sclera, 3 lid, 4 caruncle, 5 brow and 255 for unlabeled pixels. Map source class IDs by name because source numeric values can differ. Transform masks with the image's exact EXIF and crop operations, and use nearest-neighbor resizing for categorical pixels. A reviewed, eye-only foreground that meets the anatomical rubric can yield `[min_x, min_y, max_x+1, max_y+1]` over the foreground pixels. A brow, isolated lash or missing iris/sclera mask alone cannot establish the target box or eye absence. Retain manual review for closed and partial cases. Masks are optional inputs for future experiments. The current detector uses one box.

### Example annotation

This example represents a deliberately generated partial-eye fixture, with a placeholder digest to replace with the generated file's actual digest. Records supplied to the loader use one line per object. The formatted example shows the complete record.

~~~json
{
  "schema_version": 1,
  "image_id": "example-partial-eye.png",
  "source_id": "aurora-synthetic-fixture-v1",
  "source_url": "urn:aurora:fixture:partial-eye:v1",
  "license_id": "aurora-local-synthetic",
  "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "patient_group": null,
  "duplicate_group": "fixture-partial-family-001",
  "parent_image_id": null,
  "synthetic": true,
  "synthetic_method": "eye-ellipse-and-clipped-lid-v1",
  "capture_modality": "other_external_eye",
  "device_group": null,
  "width": 320,
  "height": 240,
  "eye_present": "yes",
  "eye_bbox_xyxy": [0, 62, 218, 161],
  "visibility": "inadequate",
  "quality_grade": "unknown",
  "blur_type": "none",
  "exposure_issue": "none",
  "glare": "no",
  "obstruction": "no",
  "partial_crop": "yes",
  "eye_closed": "no",
  "eligibility": "uncertain",
  "eligibility_task": "single-external-eye-v1",
  "annotation_method": "synthetic_recipe",
  "annotation_guideline_version": "phase-6.2-eye-localization-v1",
  "reviewer_role": "none",
  "reviewer_agreement": "unknown",
  "split": "train"
}
~~~

## UIC periorbital dataset and open requirements

The authors report 827 Chicago Face Database and 2,015 CelebAMask-HQ images. They cropped face images to periocular regions using MediaPipe and provided iris, sclera, lid, caruncle and brow mask annotations. The crops can inform the mask conversion rubric. The crop procedure already assumes a detectable face. The release cannot substitute for an uncropped smartphone close-up corpus with hard non-eye negatives, full-face controls and documented target-selection labels. The authors also omit iris and sclera masks for closed eyes, making an empty mask insufficient for absence labels. [Authors' methods and limitations](https://arxiv.org/html/2409.20407v2#S2.SS1)

Zenodo displays CC BY 4.0 for the release, and the author's GitHub training code lists an MIT license. The source image terms differ. Chicago Face Database limits materials to noncommercial scientific research and restricts third-party redistribution and cloud sharing. CelebAMask-HQ limits the dataset to noncommercial research and restricts onward copying, publication and distribution. Confirm coverage of UIC-derived image assets, intended local use, cloud upload and any weight redistribution with the appropriate rights holders before relying on this collection. [UIC dataset record](https://zenodo.org/records/13916845) · [Author code](https://github.com/aiolab/periorbital-dataset) · [Chicago Face Database terms](https://www.chicagofaces.org/) · [CelebAMask-HQ Dataset Agreement](https://github.com/switchablenorms/CelebAMask-HQ#dataset-agreement)

Phase 6.2 verifies the foundation using synthetic data. A genuine-image experiment still needs a rights-reviewed manifest and license registry, real smartphone images with reviewed eye boxes and named capture strata, real hard negatives and full-face controls, and separately grouped real validation data with label and duplicate audits. No UIC image archive was acquired for this work. Muse owns dataset acquisition.
