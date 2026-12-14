# Round 4 AI engineering and evidence

Round 4 retains the 979,206-parameter MobileNetV3-Small detector and its separate eye-presence, target-localizability, and box heads. The branch contains the merged Phase 4.4 baseline from PR #5. The detector still maps boxes from the letterbox to original EXIF-oriented pixel edges. Full faces with no designated target teach presence without a localizable close-up. Annotated partial and obstructed eyes remain separate strata. The default 0–1 input scaling and older checkpoints remain supported. Optional verified ImageNet initialization supplies matching normalization and a frozen trunk, including frozen batch-normalization statistics.

Known-label masks preserve negative examples and abstain from supervising unresolved rows. The pilot supports positive class weights, one fixed seed, a batch cap, early stopping, best-epoch restoration and a wall-clock budget checked between batches. Validation selection uses presence Brier loss and mean proposal IoU before thresholding, so early low-confidence boxes still inform model selection. The runner writes a SHA-256-identified checkpoint for the best completed epoch. A long individual batch may overrun the time check. Use approved data with the [audit and pilot notebook](ROUND_4_DATA_READINESS.md).

The updated ownership split keeps GPU disease-runner, disease checkpoint and upload-decoding fixes with Antigravity. The feature branch contains no Round 4 changes to those files. The [versioned capture interface](ROUND_4_CAPTURE_INTEGRATION.md) and artifact-approval contract cover the detector and learned-quality components.

## Detector evaluation

The evaluator reports presence confusion counts, F1, precision and recall, the false-positive and explicit rejection rates on known non-eyes, and a separate three-way routing table. It reports emitted-box IoU quartiles, localization recall at IoU 0.50 and 0.75 with all reference boxes in the denominator, and abstention. Results include source, capture modality, closure, obstruction, partial crop, and full-face strata. Presence score sweeps and Brier loss help diagnose confidence. Operating thresholds remain provisional. Calibrate on development groups and freeze before evaluating independent data. Eye presence, localizability, visibility and screening eligibility are separate outcomes.

The Phase 6.2 baseline run passed all 10 detector tests and 31 of 32 image-quality tests, with the optional native Haar test skipped. The synchronized Round 4 suite recorded 103 passes and two optional skips. Three inherited disease-training smoke tests were excluded. The notebook audit path accepted the synthetic test manifest for inspection and withheld training. Round 4 uses procedural images for the CPU benchmark. The benchmark used random initialization, seed 62, one PyTorch, OpenMP and OpenBLAS thread, and affinity pinned to CPU 7. AMD Ryzen 5 40, Linux x86-64, Python 3.14.10, Torch 2.15.0+cpu and TorchVision 0.29.2+cpu. Warm median/P95 used 20 samples after four warmups.

| Workload | Median ms | P95 ms |
| --- | ---: | ---: |
| 224 × 224 raw forward | 12.79 | 16.78 |
| 1463 × 1269 procedural JPEG, quality end to end | 66.49 | 69.74 |
| 4032 × 3024 procedural JPEG, quality end to end | 202.30 | 221.24 |

The checkpoint was 4,041,291 bytes. Peak resident memory was 571,836 KiB for the complete Python benchmark process, including Torch imports, model copies and the 12 MP case. All benchmark routes abstained. Latency includes the abstention workload. Real accuracy, score thresholds, localization failure rates and phone performance remain unmeasured. [Benchmark script](../scripts/benchmark_eye_detector.py)

## Learned quality comparison

The 12,543-parameter technical quality model shares three convolutional layers across seven label heads. It trains only on observed targets. The comparison trained **blur and exposure only** using generated textures with Gaussian blur and underexposure, 32 training images from eight parent textures and 16 validation images from four different parents. It used 24 CPU updates, seed 42, and a fixed learned-score threshold of 0.5. The hybrid comparison flagged a defect when either the existing heuristic or learned head flagged it.

| Research approach | Blur TP / FN / FP / TN | Exposure TP / FN / FP / TN |
| --- | --- | --- |
| Heuristic | 8 / 0 / 0 / 8 | 8 / 0 / 0 / 8 |
| Lightweight CNN | 0 / 8 / 0 / 8 | 8 / 0 / 0 / 8 |
| Hybrid OR | 8 / 0 / 0 / 8 | 8 / 0 / 0 / 8 |

The heuristic matched the generated labels and the learned blur head missed every positive. The hybrid added no benefit on this support set. Median CNN inference with preprocessing was 2.24 ms on these small fixtures. These results support leaving the quality model advisory while gathering real labels. Synthetic labels cannot supervise visibility or eligibility uncertainty. Retake instructions and eligibility continue to use the existing pipeline. An injected advisory model can report scoped scores on a candidate region or the full image. The scores carry no authority to issue or promote `ACCEPT`. [Reproduce the comparison](../scripts/compare_quality_models.py)

For authentic evaluation, check false eye candidates on circular objects and patterned textures, ambiguous multi-eye inputs, obscured or partially framed eyes, and score drift across capture sources. Use adjudicated quality labels to test whether a learned head adds signal beyond the heuristic. Report misses and uncertain cases separately. The [disease research plan](ROUND_4_DISEASE_RESEARCH.md) specifies comparison arms and readiness gates for future work.
