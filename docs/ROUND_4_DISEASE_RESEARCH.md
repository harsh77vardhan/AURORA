# Disease screening research readiness

The merged Phase 4.4 workflow already provides a MobileNetV3-Large transfer-learning pipeline, versioned candidate manifests and a grouped data-confounding audit. Inspect declared class order when loading a checkpoint. Evaluate only on inspected manifests with distinct patient and duplicate groups. Round 4 used this evidence to define a comparison. [GPU workflow](GPU_TRAINING_WORKFLOW.md) · [Disease experiment specification](../configs/disease_research_comparison.yaml)

## Evidence that affects the next experiment

- The 1,887-image original baseline has six cross-split similarity groups and all 649 Normal images are under 100 px. Keep it as a historical reference. Use its metadata-only outcome to detect the original resolution shortcut.
- The 2,951-image expanded candidate has verified similarity grouping but medical labels still come from upstream sources. The resolution-balanced candidate has 1,012 images and no 100–223 px stratum. The high-resolution candidate has only one Eyelid image in train and none in validation or test. Its four-class variant cannot establish five-class performance. High-resolution Normal images also remain source-concentrated.
- The Phase 4.4 train-to-validation study reduced v1 binary logistic-regression shortcut accuracy to 66.52% with training-only blur and exposure jitter, versus 65.38% for the majority baseline. Uniform 64-pixel downscaling dropped roughly 78% of reference edge energy. Those checks characterize inputs and shortcut predictability. The disease model's behavior after mitigation remains to be measured. [Candidate manifests](CANDIDATE_DATASET_VARIANTS.md) · [Confounding mitigation report](CONFOUNDING_MITIGATION_REPORT.md)

## Experiment design

1. Verify rights, medically adjudicated definitions, class counts by source and resolution, authentic modality, deduplication and group IDs. Reserve an independent smartphone cohort by subject and site before development. Keep derivatives and paired eyes with their parent group.
2. Compare metadata-only baselines, frozen ImageNet-feature heads, and limited fine-tuning with the same fixed manifests. Use binary Normal versus verified Abnormal on the binary and resolution-balanced arms. Record the reference-label definition for each included abnormal class. Evaluate multiclass on the expanded arm after label review and assess restricted classes separately. Compare unweighted and class-weighted losses, deriving weights from training only. Include a matched training-only augmentation arm, with a fixed, aspect-preserving evaluation transform and class/source distribution checks.
3. Fit temperature scaling on separate grouped calibration data. Choose any research operating thresholds there with preregistered sensitivity and coverage targets. Report per-class one-vs-rest sensitivity and specificity, ROC-AUC, PR-AUC, macro F1, Brier score, non-finite outputs, confusion counts and full denominators. Provide calibration plots and patient-group bootstrap intervals by source, resolution, device and quality. Where strata are too small, report counts and uncertainty explicitly. [Temperature scaling study](https://proceedings.mlr.press/v70/guo17a.html) · [External validation guidance](https://www.bmj.com/content/384/bmj-2023-074820)
4. Compare max-softmax and energy scores against documented out-of-distribution controls, including unsupported imaging domains, unfamiliar sources and hard negatives. Evaluate false-negative categories with qualified review, and publish the abstention rate and risk–coverage curves. Count held true positives separately so selective coverage cannot hide misses. Freeze models, preprocessing, calibration and thresholds before opening the external holdout. [TRIPOD+AI reporting statement](https://www.bmj.com/content/385/bmj-2023-078378)

## Independent review handoff

Claude’s bounded review identified cross-split group leakage, ambiguous label and curation columns, shared stage patience, and checkpoint provenance risks in the disease workflow. Antigravity owns these changes. Variant 01 remains a historical reference and variant 05 requires explicit binary label selection before any future use. Upload decoding is also in the integration handoff.

Training eligibility remains pending. Round 4 ran no disease classifier optimization.
