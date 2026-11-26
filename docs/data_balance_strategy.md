# AURORA Data Balancing Strategy Analysis

**Scope:** Phase 2 Refinement — Analysis and recommendations only. No balancing, oversampling, or synthetic image generation has been applied to `data/train/`, `data/val/`, or `data/test/`.

---

## 1. Current Class Distribution (Post-Cleaning & Deduplication)

After removing 1 exact duplicate, isolating 4 cross-class conflicts, isolating 339 pre-augmented `aug_*` files, and isolating 67 intra-class near-duplicates (`data/processed/metadata/split_summary.json`):

| Class | Train (`70%`) | Val (`15%`) | Test (`15%`) | Total Clean | Share (%) | Ratio to Minority (`Uveitis`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Normal` | 455 | 97 | 97 | 649 | 34.39% | 3.47× |
| `Eyelid` | 270 | 58 | 58 | 386 | 20.46% | 2.06× |
| `Cataract` | 245 | 53 | 53 | 351 | 18.60% | 1.88× |
| `Conjunctivitis` | 220 | 47 | 47 | 314 | 16.64% | 1.68× |
| `Uveitis` | 131 | 28 | 28 | 187 | 9.91% | 1.00× |
| **Total** | **1,321** | **283** | **283** | **1,887** | **100.00%** | — |

### Key Imbalance Observations

1. **Moderate Multi-Class Skew (`3.47×`):** `Normal` (`34.39%`) is nearly 3.5× larger than `Uveitis` (`9.91%`), and isolating upstream `aug_*` files increased the skew relative to raw counts (`2.91×` -> `3.47×`) because `Normal` had `0` `aug_*` images while `Uveitis` had `30`.
2. **Small Validation/Test Minority Support:** `Uveitis` has only `28` images in `val` and `28` in `test`. Accuracy alone will mask poor `Uveitis` recall; macro-averaged **F1**, **balanced accuracy**, and **per-class recall** (especially for acute conditions like `Uveitis` and `Conjunctivitis`) must be primary evaluation metrics.
3. **Compounded `Normal` Resolution Confounding:** `Normal` is both the majority class (`34.39%`) and 100% low-resolution thumbnails (`41–89 px`). Naively oversampling `Uveitis` without addressing resolution cues will not fix domain generalization.

---

## 2. Evaluation of Balancing & Mitigation Strategies

> **Golden Rule:** All balancing techniques must operate **exclusively inside the training loop / training split (`data/train/`)**. `data/val/` and `data/test/` must remain untouched and reflect clean evaluation distributions.

### 2.1 Class Weights (Loss Reweighting)

- **Mechanism:** Weight the per-class cross-entropy (or focal loss) contribution inversely proportional to training class frequency:
  - Standard inverse-frequency weights ($w_c = \frac{N_{\text{train}}}{K \cdot n_c}$) on `data/train/` (`N = 1,321`, `K = 5`):
    - `Normal` (`455`): `0.581`
    - `Eyelid` (`270`): `0.979`
    - `Cataract` (`245`): `1.078`
    - `Conjunctivitis` (`220`): `1.201`
    - `Uveitis` (`131`): `2.017`
  - Smoothed / effective-number weights ($w_c \propto \frac{1 - \beta}{1 - \beta^{n_c}}$ with $\beta = 0.999$, or square-root inverse $1 / \sqrt{n_c}$) temper gradient spikes on `Uveitis`.
- **Pros:** Zero sample duplication, preserves exact dataset size, trivial to tune and ablate, zero risk of overfitting exact repeated pixels.
- **Cons:** Can amplify gradient variance if minority samples contain noisy labels (important between visually overlapping `Uveitis` and `Conjunctivitis` redness).
- **Verdict:** **Recommended primary baseline balancing mechanism** (specifically smoothed inverse-sqrt or effective-number class weights combined with label smoothing / focal loss ablations).

### 2.2 Weighted Random Sampling (`WeightedRandomSampler`)

- **Mechanism:** Sample training mini-batches with probability $p_i \propto 1 / n_{c(i)}$ (or $1 / \sqrt{n_{c(i)}}$) so each epoch presents roughly equal numbers of each class.
- **Pros:** Stabilizes batch statistics (especially BatchNorm layers) and ensures `Uveitis` appears consistently in every mini-batch.
- **Cons:** With only `131` training images for `Uveitis`, full $1/n_c$ sampling repeats each `Uveitis` image ~3.5× more often than each `Normal` image per epoch, increasing memorization/overfitting risk unless paired with strong on-the-fly augmentation.
- **Verdict:** **Recommended as a secondary ablation** with tempered exponent ($\alpha = 0.5$, i.e., $1/\sqrt{n_c}$) rather than aggressive $1/n_c$, and never combined simultaneously with full inverse class weights (which would double-count the imbalance correction).

### 2.3 Training-Time Data Augmentation Strategy

- **Mechanism:** Apply stochastic, label-preserving transformations **on the fly during training only**:
  - Horizontal flip (`p = 0.5`) — valid for left/right eye symmetry
  - Mild rotation (`±15°`) and slight affine translation/scale (`0.95–1.05`) — models natural smartphone hand framing
  - Mild brightness/contrast jitter (`±15%`) — models indoor/outdoor smartphone lighting; **avoid aggressive hue shifts**, because scleral/conjunctival redness vs. yellow/white opacity is diagnostically critical!
  - Controlled random downscale-upscale blur augmentation during training (e.g., resizing a random subset of sharp training images down to `56–96 px` and back up) as a regularizer to test whether it reduces the `Normal` thumbnail shortcut.
- **Pros:** Increases effective visual diversity without polluting `val`/`test` or storing duplicated files on disk.
- **Cons:** Cannot create new clinical pathology diversity or fix `Normal`'s missing high-resolution texture details.
- **Verdict:** **Recommended for all training runs** (already supported via `configs/preprocessing_config.yaml` and `src/aurora/data/transforms.py`), strictly disabled for validation and test pipelines.

### 2.4 Additional Data Collection (Long-Term Fix)

- **Mechanism:** Targeted acquisition of:
  1. **High-resolution healthy (`Normal`) anterior eye smartphone photos** captured under varied natural lighting and devices (to eliminate the `41–89 px` thumbnail confound).
  2. **Clinically confirmed `Uveitis` and `Conjunctivitis` anterior photos** (the two smallest classes and the pair most prone to red-eye visual overlap).
- **Pros:** Directly solves both class imbalance (`3.47×`) and domain shift between web thumbnails and real smartphone cameras.
- **Cons:** Requires clinical partnerships, ethics/consent, and ophthalmologist annotation.
- **Verdict:** **Essential before clinical pilot deployment**; cannot be substituted by synthetic images (SMOTE/GANs) at medical screening stakes.

---

## 3. Recommended Action Plan for Future Modeling Phase

1. **Train baseline models** with **unweighted cross-entropy** first to establish a reference macro-F1 and per-class confusion matrix.
2. **Apply tempered class weights** (inverse square-root or effective-number weighting) + **training-only smartphone-realistic augmentations** as the first balancing experiment.
3. **Evaluate resolution-confounding sensitivity** explicitly (e.g., test `Normal` predictions on high-resolution external healthy eyes) before trusting validation accuracy.
4. **Do not use offline SMOTE or synthetic image generation**; reserve `data/processed/isolated/augmented_aug_prefix/` strictly outside `val`/`test`.
