# Historical dataset review

The decision below describes the original dataset stage. The current public-data release expands the corpus and is documented in [public_data_card.md](public_data_card.md) and [public_data_pipeline.md](public_data_pipeline.md).

# AURORA Dataset Review & Expansion Evaluation (Phase 1 Refinement)

**Current Primary Dataset:** `orvile/eye-diseases-classification` (`data/raw/eye-diseases-classification/` -> cleaned `1,887` images across `Normal`, `Cataract`, `Eyelid`, `Conjunctivitis`, `Uveitis`)  
**Current Baseline Reference:** `andrewmvd/ocular-disease-recognition-odir5k` (`data/raw/odir-5k/`, retinal fundus baseline only)  
**Decision:** **Keep the current primary dataset unchanged**; do not merge any external dataset into the active classification splits at this stage.

---

## 1. Evaluation Criteria

Candidate datasets were evaluated against five strict criteria aligned with AURORA's smartphone anterior-eye screening vision:

1. External / anterior-segment eye photography compatible with smartphone cameras
2. Public availability and clear, verifiable open licensing
3. Compatible ocular disease classification labels (or verified healthy anterior controls without capture-protocol confounding)
4. Clean image quality (minimal synthetic noise, non-conflicting labels)
5. Material improvement to class coverage, sample count, or lighting/device diversity

---

## 2. Candidate Datasets Evaluated

| Dataset Name | Source | License | Images | Classes / Labels | Why It Was Considered & Decision |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Eye Conjunctiva Segmentation Dataset** (Rahman et al., 2023) | Mendeley Data (`doi:10.17632/yxwjgcndg2.1`) | `CC BY 4.0` | 547 | Conjunctiva segmentation masks (OnePlus 9R / 9Pro, ~3000×4000 px) | **Rejected for direct classification merge.** Real smartphone resolution & device diversity are strong, but it lacks ocular disease labels and every image has the lower eyelid manually pulled down—introducing a severe finger-pull/framing confound if labeled `Normal`. Recommended later only for conjunctiva ROI segmentation or domain adaptation. |
| **EYES-DEFY-ANEMIA** | Kaggle (`harshwardhanfartale/eyes-defy-anemia`) / IEEE DataPort | `CC BY-SA 4.0` | 218 | Hemoglobin levels & conjunctiva masks (Samsung S6) | **Rejected.** Uses a specialized magnifying spacer + LED lighting rig and pulled-down lower eyelids for anemia estimation rather than natural smartphone anterior disease screening. |
| **Cataract Classification Dataset** | Kaggle (`akshayramakrishnan28/cataract-classification-dataset`) | `CC BY-SA 4.0` | 410 | `immature` cataract, `mature` cataract | **Rejected.** Covers only 2 cataract sub-grades (missing `Normal`, `Conjunctivitis`, `Eyelid`, `Uveitis`) and ships pre-resized (`416×416`) with injected 5% salt-and-pepper noise. |
| **Cataract Eye Dataset — 3-Class Mobile Screening** | Kaggle (`suyog17/cataracteyedata`) | `Unknown` | 13,669 | `Cataract`, `Normal`, `Non-eye` | **Rejected.** Fails clear-licensing requirement (`Unknown` license), lacks patient-level split provenance, and covers only `Cataract` vs. `Normal` (+ food images as `Non-eye`). |
| **Eye Detection Dataset** | Kaggle (`icebearogo/eye-detection-dataset`) | `CC BY-NC 4.0` | ~2,000 | Eye region bounding boxes (YOLOv8) | **Rejected for classification.** Object-detection ROI boxes rather than disease classes; may be revisited separately if an automatic eye-crop pre-detector is added later. |

---

## 3. Conclusion

No reviewed public dataset materially improves AURORA's 5-class anterior disease classification without introducing **label mismatch**, **capture-protocol confounding** (pulled-down lower eyelids), **synthetic noise**, or **unclear licensing**.

Accordingly, AURORA retains **`orvile/eye-diseases-classification`** (`1,887` cleaned canonical images) as the sole primary classification dataset for Phase 3 preprocessing, while documenting smartphone-captured clinical data collection (especially high-resolution `Normal` and `Uveitis` samples) as a dedicated future data expansion goal.
