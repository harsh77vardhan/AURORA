# Phase 6.2 dedicated eye detector

Phase 6.2 adds a separate offline research detector for external anterior-eye photographs. The [research report](EYE_LOCALIZATION_RESEARCH.md) documents the close-up Haar failures and the rationale for a single shared MobileNetV3-Small model.

## Training and evaluation

The model consumes an EXIF-oriented RGB image letterboxed to 224 × 224 by default. A globally pooled head estimates anatomical eye presence. Spatially pooled features separately estimate whether one designated target is localizable and predict its normalized box. The loader maps coordinates with each axis's actual post-rounding scale. Inference clips to the real-image portion of the letterbox, then returns original-resolution half-open pixel edges.

Each known presence or localizability label contributes binary cross-entropy. Verified eye boxes contribute smooth L1 and generalized IoU loss. Unknown labels contribute no corresponding supervised loss. The bounded training loop uses AdamW and reports one evaluation per epoch. It takes ordinary PyTorch batches, with the versioned JSONL loader providing the intended research inputs. The model initializes at random and the quality code never fetches pretrained assets.

Evaluation reports presence precision and recall at the configured high threshold, explicit non-eye rejection and high-presence false positives among known negatives, abstention on all samples, mean IoU for emitted candidates with reference boxes, and localization recall across **all** reference boxes at IoU 0.50 and 0.75. A failed localization counts as a miss in recall. Undefined rates are null. Full-face controls, partial crops, obstruction and closure have their own strata. Box overlap is calculated in normalized letterbox coordinates after clipping predictions to the actual raster area. The default 0.20 negative threshold and 0.80 presence and localizability thresholds are provisional software settings.

Use the [Muse data contract and conversion specification](EYE_LOCALIZATION_DATA.md) for one common schema-valid manifest across all splits. Use the reviewed manifest to construct train and validation datasets on the same canvas. The [Colab-compatible smoke notebook](../notebooks/phase_6_2_eye_detector_smoke.ipynb) illustrates the API on generated tensors. Freeze the selected operating point before the independent test.

## Quality integration

The quality CLI reports a default detector status of unavailable when called without an adapter. It can load an explicitly supplied research checkpoint with a trusted SHA-256.

~~~bash
python scripts/check_image_quality.py capture.jpg \
  --experimental-learned-eye-model /path/to/detector.pt \
  --model-sha256 APPROVED_ARTIFACT_SHA256 \
  --research-approval /path/to/trusted-approval.json
~~~

The current CLI also requires an independent research approval. See the [capture contract](ROUND_4_CAPTURE_INTEGRATION.md). The checkpoint loader verifies a digest and file size before reading tensor-only state on CPU. Checkpoints carry a format version and detector configuration. The standard CLI withholds synthetic checkpoints. A smoke-test API option can load them, with explicit non-eye rejection disabled for those weights. A reviewed research checkpoint may emit `not_eye` when the presence score is low and the location score does not conflict. Ambiguous evidence, malformed boxes and inference failures yield `uncertain`. Missing or invalid artifacts yield `unavailable`.

A candidate region can drive the existing provisional blur, exposure and crop measurements. The detector has no visibility output. Closure and obstruction require a separately validated visibility signal. The pipeline can return `UNCERTAIN`, `RETAKE` for provisional capture defects, or `REJECT` for input failure or experimental non-eye classification. The adapter cannot establish visibility for an `ACCEPT` result.

## Verification and measurement

Only generated fixtures and tensors were used for Phase 6.2 optimization and CPU measurement. Genuine validation was unavailable. A real pilot needs a rights-cleared set of authentic close-up smartphone eye photographs with reviewed target boxes, genuine non-eye negatives and full-face controls, closed/partial/obstructed examples, and a grouped holdout with reviewed labels. The existing public demonstration photos from Phase 6.1 do not meet those requirements. The UIC listing and its underlying source terms are documented in the [Muse data handoff](EYE_LOCALIZATION_DATA.md).

The synchronized checkout passed all 10 dedicated detector tests. The combined CPU suite had 85 passes and two optional skips for the older external Haar artifact and locally materialized baseline splits. Two inherited classifier-optimization tests were excluded. The optional notebook's code cells also ran in the local CPU environment.

Verify with an installed CPU checkout:

~~~bash
python -m unittest discover -s tests -p 'test_eye_detector*.py' -v
python scripts/benchmark_eye_detector.py --repeats 30 --warmups 5
~~~

### Synthetic CPU benchmark

The detector has **979,206 parameters**. The serialized model-only checkpoint was **4,040,843 bytes**. The run used an AMD Ryzen 5 40 with Radeon Graphics, Linux 7.3.7-2-cachyos x86-64 (glibc 2.44), Python 3.14.10, Pillow 13.0.0, PyTorch 2.15.0+cpu and TorchVision 0.29.2+cpu. Process affinity was CPU 7, with one PyTorch intra-op, inter-op, OpenMP and OpenBLAS thread. Random initialization used seed 62.

The 224 × 224 model's warm forward pass took **6.86 ms median / 8.95 ms P95**. Digest verification, checkpoint loading, tensor validation and model construction took **55.60 / 56.52 ms** with the runtime already imported. Loading used five timed calls after one warmup, so P95 is the maximum. Other stages used 30 timed calls after five warmups and nearest-rank P95.

| Procedural JPEG (pixels) | Encoded bytes | Letterbox and tensor (ms) | Adapter on decoded image (ms) | Quality end to end (ms) |
| --- | ---: | ---: | ---: | ---: |
| 512 × 512 | 7,507 | 1.50 / 1.55 | 8.65 / 8.82 | 18.15 / 25.25 |
| 1463 × 1269 | 41,023 | 5.79 / 5.84 | 12.91 / 13.49 | 37.00 / 37.85 |
| 4032 × 3024 | 216,749 | 27.81 / 47.74 | 34.89 / 38.24 | 114.07 / 117.21 |

All timed fixtures took the abstention route. The timed end-to-end workload includes local reads, JPEG decoding, normalization, whole-image measurements, tensor preparation and detector inference. Candidate-region processing is covered by a separate synthetic test. The timing workload establishes CPU cost for the stated fixtures. Real-image accuracy, false positives, localization recall, memory use and on-phone latency remain unmeasured.
