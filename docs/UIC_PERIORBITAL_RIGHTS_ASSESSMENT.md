# UIC Periorbital Segmentation Dataset — Upstream Rights & Licensing Assessment

**Assessed Record:** Zenodo `10.5281/zenodo.13916845` (`Segmentation Dataset for Periorbital Segmentation and Distance Prediction`, G. Nahass & D. Yi, Oct 2024)  
**Repository:** `github.com/aiolab/periorbital-dataset` (`MIT` license for training code)  
**Zenodo Archive:** `periorbital_dataset.zip` (`190,109,344` bytes, `md5:6d4dedd89604696258f36048b83452cb2`)  
**Zenodo Metadata License:** `CC BY 4.0`

---

## 1. Technical Structure (Verified via Zenodo API & `parse_json.py`)

- **Annotation Format:** COCO-format JSON (`parse_json.py` uses `pycocotools.coco.COCO` and `coco2voc_aux.annotations_to_seg`) mapping left and right anatomical periorbital structures (iris, sclera, eyelid, caruncle, brow).
- **Suitability for Eye Localization:** Technical mask geometry can yield tight anatomical bounding boxes around visible ocular structures, **but** per the authors' documented methodology (`arXiv:2409.20407v2` §2.1), masks are omitted for closed eyes—meaning an empty mask cannot be treated as `eye_present: "no"`.

---

## 2. Upstream Source Image Rights & Restrictions

Although Zenodo displays `CC BY 4.0` for the compiled release, the underlying photographs were derived from external facial databases with stricter upstream terms:

1. **Chicago Face Database (CFD):**
   - **Terms:** Restricted to **non-commercial scientific research** only; prohibits third-party redistribution and unauthorized cloud sharing.
2. **CelebAMask-HQ:**
   - **Terms:** Restricted to **non-commercial research** only; prohibits onward copying, publication, and redistribution.

---

## 3. AURORA Data Governance Decision

- **Current Status:** **QUARANTINED / NOT ACQUIRED FOR REDISTRIBUTABLE TRAINING** on `data/round-4-eye-localization`.
- **Rationale:**
  1. Upstream CFD and CelebAMask-HQ terms restrict third-party redistribution and cloud sharing (e.g., uploading derived archives to shared Google Colab/Kaggle pipelines).
  2. AURORA's Phase 4.4 / Round 4 policy prioritizes **permissively licensed (`CC0` / `MIT` / `CC BY 4.0`)** datasets with unambiguous redistribution/research rights (`prasadvpatil/mrl-dataset` `CC0`, `amineipad/drowsiness-driver-detection-yolo26` `MIT`, `aungmyopaing/everyday-household-objects-dataset` `MIT`, and `orvile/eye-diseases-classification` `CC BY 4.0`).
- **Condition for Future Use:** Only use UIC locally inside an approved institutional non-commercial research environment after explicit rights-holder verification, never committing or redistributing derived image copies.
