# Round 5 detector handoff

## Decision

The delivered PR #7 manifest and images pass integrity and coordinate checks. **Zero rows are currently approved for this detector training run.** The source-by-source review found unresolved image rights for parts of the collection, missing subject grouping across all sources represented in validation, imported targets without recorded review, a materially incorrect eye box, and no labeled smartphone close-up stratum. These limitations also prevent a scientifically useful smaller pilot from this delivery. No detector optimization, threshold calibration, final internal test, or checkpoint export ran. The release deadline is **January 3, 2027**. Antigravity’s local frozen-pilot registry and rights audit refer to the same manifest. Their source-level research allowances leave the box, split, and intended-modality blockers open.

| Input | Verified value |
| --- | --- |
| Data handoff | PR #7, `65f8117`, branch `data/round-4-eye-localization` |
| Local manifest | `/home/harsh/Documents/AURORA/data/localization_prepared/v1/annotations.jsonl` |
| Local images | `/home/harsh/Documents/AURORA/data/localization_prepared/v1/images/` |
| Delivered manifest SHA-256 | `df6e4e51bc3ad19a4dba946e9bd66f933659223c7520e1bec1743ffea161b6a8` |
| Training manifest SHA-256 | None selected or frozen for training |
| Model artifact | None created. Existing checkpoints were preserved. |
| AI baseline and Round 5 tooling | `2a871d2` and `d943798` respectively |

[PR #7 handoff and published archive digests](https://github.com/harsh77vardhan/AURORA/blob/65f8117/docs/handoffs/ROUND_4_DATA_FOR_CODEX.md) · [Draft PR #3 and final commit history](https://github.com/harsh77vardhan/AURORA/pull/3)

## Integrity and annotation semantics

The actual v1 loader validated flat unique IDs, group, lineage, and annotation constraints. All **11,147** image filenames matched the manifest. The shared decoder verified the encoded SHA-256, dimensions after EXIF orientation, and valid decoding on every row. The three local archive hashes matched PR #7. The reproduced PR #7 validator returned zero cross-split collisions for recorded patient IDs, duplicate IDs, exact hashes, and flip-aware dHash distance ≤3. The strict pilot gate returned zero usable, 11,147 uncertain, and zero missing or excluded assets before training. These checks cannot establish subject independence for the 7,147 rows with missing IDs, including all 989 validation rows.

The targets below describe what the loader can encode from the **imported delivery**, before the rights and evidence gate. All 11,147 rows have `annotation_method=imported` and `reviewer_agreement=unknown`. They are flagged authentic in the manifest. That flag does not verify capture provenance.

| Split | Rows and presence targets | Localizability targets | Box targets | Approved rows |
| --- | ---: | ---: | ---: | ---: |
| Train | 9,177 | 3,108 | 1,243 | 0 |
| Validation | 989 | 555 | 126 | 0 |
| Internal test | 981 | 546 | 116 | 0 |
| Total | 11,147 | 4,209 | 1,485 | 0 |

Presence-only positive rows keep localizability and box targets unknown. Explicit full-face controls remain presence-positive and localization-ineligible. One driver source box alone does not designate the intended close-up target.

### Source decisions

| Source | Records | Audit and required correction |
| --- | ---: | --- |
| Driver_Drowsiness_YOLO v4 | 2,526 | Roboflow and the archive README both declare CC BY 4.0 for the release. The sampled membership mixes tight eyes, wider faces, and other framing. The release page does not establish grouping or original image rights for the mix. Review underlying source/attribution, group subjects or clips, and re-review the box and full-face task labels. |
| MRL eyes | 4,000 | The original lab release describes infrared eye crops and eye-state labels, which can support an infrared presence/closure stratum after rights review. The Kaggle mirror's CC0 claim was not verified from the original publisher. This delivery has 3,998 train rows, zero validation rows, two internal-test rows, and no eye bounding boxes. |
| AURORA public v1, primary and mobile | 2,938 | Retain the source-specific attribution and rights trail. The sampled rows include varied external-eye framing, with no reviewed target box or subject IDs. These are presence annotation candidates. |
| Everyday household objects | 1,683 | The handoff records uploader MIT terms. The local archive had no readable license or source README. The sample includes product and promotional imagery. Verify original-source rights, review actual eye absence and scene groups, and acquire capture-matched hard negatives under Antigravity's ownership. |

[Roboflow release and attribution](https://universe.roboflow.com/driver-drowsiness-59y8h/driver_drowsiness_yolo-2duii) · [MRL lab’s original dataset description](https://mrl.cs.vsb.cz/eyedataset.html) · [AURORA public-data card](../public_data_card.md)

Manual review used 25 deterministic train-only samples, five each from driver single-box, driver full-face, MRL, AURORA and household objects. Four sampled driver boxes covered a recognizable eye or eyelid. The box in `loc-003304-146907c6f5.jpg` enclosed a face on a wider vehicle frame. The five full-face controls showed wider or multiply visible eye framing. The five MRL examples were grayscale eye regions with open or closed states. The sampled household images included catalog photos and a promotional composite. These observations identify correction targets, rather than replacing the original annotations or estimating corpus-wide error. The sample pixels were kept local.

## Measured shortcuts

A fixed-seed logistic regression trained on delivery train labels and scored the 989 validation rows. Both partitions used their original split. The internal test was used for file integrity only. I used no disease labels and did not score it for model performance.

| Non-medical features | Validation accuracy | ROC AUC |
| --- | ---: | ---: |
| Majority | 72.90% | — |
| Dimensions and aspect ratio | 73.00% | 0.6213 |
| Brightness, contrast and Laplacian variance | 81.60% | 0.8130 |
| RGB border mean and standard deviation | 81.19% | 0.7776 |
| Combined image features | 87.77% | 0.9266 |
| Source ID only | 100.00% | 1.0000 |

All negative rows come from household objects. Each source has just one delivered presence class. The combined feature baseline classified 70.52% of household validation negatives correctly, versus 89.55% for driver, 96.04% for mobile and 100% for primary rows. MRL is absent from validation. These are shortcut diagnostics against delivery labels. They do not estimate eye-detector accuracy.

## Executable delivery

- [Audit script](../../scripts/audit_round5_detector.py) reproduces the checksum, file integrity, loader inspection and train/validation-only shortcut analysis. Use the local manifest and image paths above with `--expected-sha256`.
- [Detector pilot](../../scripts/run_eye_detector_pilot.py) and the [Colab notebook](../../notebooks/round_4_detector_pilot.ipynb) enforce the audited-manifest gate. After a valid handoff, freeze a single grouped manifest, use seed 42, cap the first pilot at five epochs or 30 minutes, and begin with an eight-image throughput check. Evaluate random initialization and a frozen MobileNetV3-Small only if its weights and use terms are verified separately. The local cache contains a Large checkpoint and no verified Small initialization. The detector architecture is unchanged.
- [Frozen holdout evaluator](../../scripts/evaluate_eye_detector_holdout.py) requires a trusted research approval, a pinned artifact digest, and the same manifest fingerprint embedded in checkpoint provenance. It uses the recorded detector thresholds. Run the internal test once after threshold selection. Keep external smartphone evaluation in its distinct grouped split, with reviewed smartphone boxes and non-eye controls. It reports localizability accuracy, false-negative rate, selective presence coverage/error, IoU, source strata and bounded example IDs.
- [Versioned capture contract](../ROUND_4_CAPTURE_INTEGRATION.md) is the December 17 fallback. With no detector supplied, the bounded bytes or decoded RGB entry points return technical defects and retake instructions where supported, eye localization unavailable, and screening authorization false. Antigravity can integrate this path immediately. Newly trained weights need independent review before loading. Backend and GPU disease-runner changes remain in Antigravity's scope.

### Release gate for Antigravity

The working copy of `integrate/round-5-aurora-system` has a separate quality routing implementation. In the inspected version, `backend/app/adapters/quality_adapter.py` can mint technical `ACCEPT` from adapter-reported visibility. `backend/app/services/screening_service.py` then gates disease inference on that status and the research flag without an independent screening-authorization check. This is an open integration blocker, outside the AI PR’s file ownership.

The December 17 capture-only fallback uses the shared `assess_decoded_capture` after the bounded decoder and keeps disease inference off for all user-provided uploads through this contract. Gate any downstream screening on independent authorization, with a test proving the disease adapter is untouched when a visibility claim is present and authorization is false. A deterministic service check on the in-progress branch invoked a disease-adapter spy once when the injected visibility claim produced ACCEPT, despite authorization being false. The check used a procedural PNG and did not run a real disease model. The AI contract always returns `screening_authorized=false`. The deterministic checks covered valid opaque, dark, transparent and corrupt requests in no-model mode.

## CPU and quality evidence

The Ryzen 5 40 system reported eight logical CPUs and no CUDA. At 224 px, a generated batch of eight took **152 ms** median for forward/backward with the backbone frozen and **461 ms** unfrozen, five measured batches per case. This infrastructure timing excludes decode, disk I/O, augmentation and real optimization evidence. The candidate collection remains blocked on data rather than compute.

The random-weight detector benchmark used one PyTorch thread pinned to CPU 7, Python 3.14.10, Torch 2.15.0 CPU, and TorchVision 0.29.2 CPU. Five warmed-process initializations measured **143.82 / 179.24 ms** median/P95. Twelve runs after three warmups measured **15.92 / 26.60 ms** raw forward, **78.31 / 87.19 ms** end to end at 1463×1269, and **220.02 / 267.95 ms** at 4032×3024. The checkpoint used 4,041,291 bytes, and benchmark process peak RSS was 570,788 KiB. This run cannot substitute for the trained-artifact benchmark. The installed OpenCV 5 build lacks the Haar classifier API. The pinned Phase 6.1 development experiment remains the comparison reference. [Earlier Haar results and limitations](../IMAGE_QUALITY_PHASE_6_1_EVIDENCE.md)

The learned blur head gave mean scores **0.4332** on sharp normal-light fixtures, **0.4356** on blurred normal-light fixtures, **0.4497** on sharp dark fixtures, and **0.4502** on blurred dark fixtures, four examples each. Every dark score exceeded every normal-light score. Lowering the threshold would trade missed blur for exposure-driven false positives. The observed association does not establish the mechanism on authentic photos. The heuristic caught both defect sets, and the learned model caught all eight exposure cases and zero blur cases. Keep heuristic ROI sharpness and exposure as the technical baseline, with learned quality advisory. [Reproduce the generated experiment](../../scripts/compare_quality_models.py)

## Verification status

110 tests ran on the synchronized feature branch, with 108 passes and two optional skips for the native Haar asset and local disease data integration. Three inherited disease optimization smoke tests were excluded from this run. Five new holdout CLI tests cover a frozen digest, checkpoint provenance, required smartphone coverage for an external cohort, non-finite report rejection, and overwrite protection. Ruff, Python compilation and Git diff checks passed for the touched AI files.

## Deadline checkpoints

| Date | AI lane evidence or delivery |
| --- | --- |
| December 17, 2026 | Verified capture fallback available now. Launch supervised detector work only with a corrected, rights-cleared grouped manifest. |
| December 21, 2026 | Record the technical capture and disease-data readiness decisions with Antigravity. |
| December 25, 2026 | Disease-model research remains conditional on independently verified label and split readiness. |
| December 29, 2026 | Verify application integration and the fail-closed capture response together. |
| January 3, 2027 | Deliver the tested, documented V1.0 research prototype and cite the recorded blockers in the demonstration. |

For the next detector intake, prioritize independently cleared smartphone eyes, matching no-eye scenes, identifiable subject or recording groups, and a reviewer-approved box policy. Preserve technical and disease label separation. Keep non-public permissions records and capture pixels outside the PR.
