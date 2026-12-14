# Round 4 capture integration contract v1

The server can report a technical capture decision and research localization evidence. Screening authorization is always false in this interface. Detector-provided visibility cannot authorize screening or technical acceptance through the backend entry points. The file-based checker retains an explicit synthetic ACCEPT demonstration for test fixtures.

| Use case | Python entry point |
| --- | --- |
| A request supplies JPEG, PNG or WebP bytes | `aurora.quality.integration.assess_capture(payload, config, detector, quality_predictor=...)` |
| An upstream stage already decoded and oriented bounded RGB | `aurora.quality.integration.assess_decoded_capture(image, config, detector, quality_predictor=...)` |
| An upstream stage needs decoded pixels for more than one authorized operation | `aurora.quality.image_validation.decode_image_payload(payload, config)`, then pass the image to the decoded capture entry point |

The encoded entry point applies byte, pixel, still-image, format, transparency and EXIF checks. Pass already bounded, oriented RGB only to the decoded entry point. That entry point checks raster constraints and measures the pixels without another decode. Encoded byte limits still belong at the ingress or decoder, before constructing the PIL image. Subject photos stay in memory on these paths. You can use the same oriented image for separate downstream operations once their own authorization permits it.

Both entry points return a dictionary for JSON serialization. The [response schema](ROUND_4_CAPTURE_RESPONSE.schema.json) specifies the envelope and model descriptors. Tuples serialize as arrays. The `capture.status` field can be `REJECT`, `RETAKE`, or `UNCERTAIN`. Those are technical outcomes. `capture.eye_status` can be `not_evaluated`, `unavailable`, `uncertain`, `not_eye`, or `eye_detected`. A candidate box uses integer, half-open pixel edges `[left, top, right, bottom]` in the original EXIF-oriented resolution. A box says where the candidate is. A successful localizer still leaves `capture.visibility` unknown. Untested or ambiguous cases abstain. An approved research detector can report experimental absence. The pipeline uses existing measurements and retake feedback. Optional learned-quality scores are scoped to the candidate region or whole image and stay advisory. Timing is in milliseconds and measures the request-side path, excluding model initialization. `timing_scope` states whether decoding is included.

~~~json
{
  "schema_version": 1,
  "screening_authorized": false,
  "scope": "technical_capture_research",
  "timing_scope": "includes_decode",
  "box_coordinates": "exif_oriented_pixel_edges_xyxy",
  "capture": {
    "status": "UNCERTAIN",
    "eye_status": "unavailable",
    "measurements": {},
    "problems": ["eye_not_established"],
    "instructions": ["Ensure the eye is visible; automated eligibility is unavailable or uncertain."],
    "uncertainty": "Eye presence not established; do not screen",
    "processing_ms": 0.0,
    "provisional": true,
    "eye_bbox": null,
    "visibility": "unknown"
  },
  "models": {
    "eye_localization": {"available": false, "artifact": null},
    "learned_quality": {"available": false, "artifact": null}
  }
}
~~~

## Artifact integrity and approval

The returned model descriptor, when present, includes availability, SHA-256, architecture, data kind, model version, experiment ID and verification scope. A SHA-256 proves that loaded bytes match a pin. The trainer writes architecture, training and model configuration, experiment ID, version, data kind, dataset manifest and preprocessing fingerprints, and evaluation evidence into its checkpoint. The SHA-256 is external to the checkpoint because it fingerprints the final bytes. The detector pilot records it in the output JSON after atomically saving a best checkpoint. Save learned-quality checkpoints to a separate directory with `save_quality_checkpoint`. Keep all experimental outputs away from the disease checkpoint directories.

The detector and quality loaders require a second trusted-server input for reviewed research checkpoints. Build `ResearchApproval(artifact_sha256, model_version, review_reference)` from a reviewed deployment-side registry. The approval must match the pinned digest and model version. Passing a checksum or setting `reviewed_research` in a checkpoint alone leaves the artifact unapproved. Keep the registry in server configuration. A captured photo, client fields, or checkpoint metadata cannot grant approval. The separate synthetic-load override is for local verification. It cannot establish eye absence or authorize screening.

The local learned-detector CLI now takes `--experimental-learned-eye-model`, `--model-sha256` and `--research-approval` for approved research use. The approval file is a JSON object with `artifact_sha256`, `model_version` and `review_reference`. For an approved learned-quality checkpoint, call `load_quality_predictor` with the same trusted approval object and catch a failed load by omitting the advisory model. A failed detector load exposes `unavailable`. The independent approval scope covers technical research use only.

[Deterministic integration regression tests](../tests/test_round4_integration.py) · [Antigravity dataset handoff](ROUND_4_DATA_READINESS.md)
