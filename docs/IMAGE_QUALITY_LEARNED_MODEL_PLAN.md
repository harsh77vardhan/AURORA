# Learned image quality evaluation plan

Start after the [annotation contract](IMAGE_QUALITY_DESIGN.md#dataset-contract-for-muse) yields a reviewed dataset with an explicit one-eye capture rubric and verified group independence. Record unknown labels, double-review agreement, adjudication outcomes and counts by defect and source before fitting. Keep disease labels outside the quality model's inputs and targets.

## Comparisons

Use the same dataset, grouped splits, annotation rubric and evaluation metrics for all three arms.

| Arm | Input and policy | Question |
| --- | --- | --- |
| Heuristics | Bounded oriented RGB decode, native dimensions and grayscale blur, intensity, contrast and clipping statistics. Use region statistics where eye localization is available. Report software routes including detector abstention. | What does the existing CPU pipeline achieve, and which errors persist across devices and lighting? |
| Lightweight CNN | Try MobileNetV3-Small on a 224 × 224 oriented RGB full view, letterboxed with a fixed padding and resize policy. A separate crop head can use a validated eye box with fixed context. | Can learned features resolve eye presence, visibility and defects on authentic captures from independent groups? |
| Hybrid | Keep input validation and authorized capture-domain checks deterministic. Combine learned eye presence, visibility and quality scores with native-resolution and regional measurements. Abstain when the eye region or model scores provide insufficient evidence. | At comparable false-accept risk, how much usable coverage does the combined policy deliver? |

The candidate backbone was designed for mobile CPUs. Measure the latency and error trade-off again for the AURORA data and target runtime. Before acquiring weights, record their version, source, SHA-256 and reuse or redistribution terms. [MobileNetV3 paper](https://arxiv.org/abs/1905.02244v5)

## Inputs, targets and training

Decode and orient first, retaining native dimensions and mapping any box back to that coordinate space. Retain the bounded region metrics before resizing a crop. Track padding and scale in subgroup evaluation, since resize artifacts and source resolution already confound the repository's disease baseline.

| Output | Examples and loss |
| --- | --- |
| Eye presence and capture domain | Binary cross-entropy for known eye presence. Use categorical cross-entropy for documented capture types when a domain head is justified. |
| Eye localization, if trained | Regress normalized box coordinates using a smooth L1 loss and an IoU penalty on rows with verified boxes. Evaluate the box obtained from the full view before evaluating any crop heads end to end. |
| Target eye visibility | Binary cross-entropy for known adequate/inadequate labels. |
| Photographic quality and defects | Two cumulative ordinal cross-entropy terms for low/medium/high grade. Use independent binary cross-entropy for recorded glare, obstruction, partial crop and closure. Use categorical cross-entropy for known blur and exposure categories, including `mixed` and `unspecified`. |
| Task eligibility | Start with the versioned routing policy. If a learned research eligibility head is evaluated, apply binary cross-entropy to adjudicated usable/unusable targets and publish its errors separately. Route insufficient evidence to `UNCERTAIN`. |

Mask unknown and uncertain task labels. Average each loss over the batch's known labels for that task and omit the term when no labels are known. Establish task weights and class balancing from training data and grouped validation. Log per-task sample counts so sparse labels are visible.

Pilot with a frozen backbone and train the task heads. Use early stopping on grouped validation and try controlled backbone unfreezing only after a reviewed comparison. Keep augmentations in training and update defect labels when transformations alter quality, crop or visibility. Validate on authentic phone captures, with synthetic results reported as a distinct stress test. Compare a metadata-only shortcut baseline using source, device and resolution, and report whether high-resolution usable and unusable examples are available across sources. Log model, code, manifest and preprocessing revisions with each run.

## Splits, calibration and false accepts

- Join patient, exact/near-duplicate and derivative groups before splitting. Assign about 70/15/15 of available development data to train, validation and internal test. Hold out entire source/device cohorts for external testing and verify no overlapping families. Stratify grouped development splits where feasible by usability, modality and defect. Reserve grouped calibration data within validation or use out-of-fold validation predictions when data is scarce.
- Fit temperature scaling on validation logits for eligible heads and check reliability, Brier score and negative log likelihood. Use only validation to choose routing thresholds. Compare risk–coverage curves for all arms. Preregister the false-accept target and the maximum acceptable upper confidence bound with the project owner before calibration. Choose the highest usable coverage that meets the bound. Keep an abstention route where sample sizes or evidence are insufficient. [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) and [selective classification](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)
- Stress-test acceptance on sharp non-eye inputs, full faces, unsupported modalities, obscured targets and authentic hard negatives with strong lighting or focus metrics. Require eye, capture domain and visibility evidence before any future acceptance policy is considered. Give a retake instruction only when a correctable defect has enough evidence. Freeze model, preprocessing and operating thresholds before the internal and external tests. A failed external evaluation requires a new development cycle and an independent future test.
- Report false accepts per known unusable input, including separate non-eye and unusable-eye denominators, and unusable inputs per accepted image. Report false rejects and false retakes separately per known usable input, retakes on correctable inputs, abstention per input, decision coverage and the full confusion table. Include denominators and patient/duplicate-group confidence intervals. Report eye-presence precision/recall and average precision, eye-box IoU, visibility and defect precision/recall, and ordinal grade error. Break out authentic/synthetic, device, source, capture framing, lighting, resolution, and available skin tone and ocular-appearance strata. Report uncertain ground truth separately from binary rate calculations.

## CPU and smartphone evaluation

Compare float and quantized CPU inference after export, with matching orientation, color, resize and crop preprocessing. Candidate deployment path is ExecuTorch with XNNPACK for ARM and x86. Recheck calibration and false accepts against the exported artifact. Measure cold initialization, warm median/P95 decode and inference latency, end-to-end latency, peak memory, package and weight size on a reference laptop and representative lower- and mid-range phones. Record device, OS, threads, input dimensions and sample count. Use versioned local artifacts and keep assessment offline. [ExecuTorch XNNPACK documentation](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-arch-internals.html)

Phase 6.1 delivers this evaluation design. Training and any subsequent enablement require reliable annotations and review of the independent evaluation evidence.
