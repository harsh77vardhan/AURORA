# AURORA Frontend Safety Specification

**Document Status:** `DRAFT FOR CLINICAL REVIEW — NOT CLINICALLY VALIDATED`  
**Target Scope:** `frontend/` Static PWA (`en` / `hi`)  
**Phase Context:** Prepared during Phase 4.3 (`fix/phase-4.3-engineering-reliability`) as a clinician-reviewable specification. **No frontend code is modified on this branch.**

> **Non-Diagnostic Boundary (`[VERIFIED]`):** AURORA (Automated Unified Retinal & Ocular Recognition Assistant) is an anterior eye screening and referral-support research prototype. It is **NOT** clinically validated, **NOT** a diagnostic medical device, and **NOT** a replacement for an ophthalmologist or optometrist.

---

## 1. Current Safety Gaps (Verified in `frontend/src/`)

The following behaviors were directly observed in `frontend/src/content.js`, `frontend/src/app.js`, `frontend/src/views.js`, and `frontend/src/photo.js`:

1. **No Red-Flag Inspection or Urgent Short-Circuit (`[VERIFIED]`):**
   - `continueQuestion()` ([`frontend/src/app.js#L243-L261`](../frontend/src/app.js#L243-L261)) records `state.draft.answers[question.id]` for all 6 questions (`eye`, `symptoms`, `duration`, `pain`, `vision`, `injury`) and unconditionally routes the user to `"capture"` (or `"report"` when editing), regardless of severity.
   - Selecting `vision === "sudden"` (*"Sudden loss of vision"*), `pain === "strong"` (*"Strong pain"*), or `injury === "yes"` (*"Yes, or something got into my eye"*) still forces the user through `captureView` ([`frontend/src/views.js#L145-L169`](../frontend/src/views.js#L145-L169)) to take or upload a photo before reaching guidance.
2. **Static Neutral Output & Non-Urgent Referral for Personal Checks (`[VERIFIED]`):**
   - In `bandTag()` ([`frontend/src/views.js#L228-L232`](../frontend/src/views.js#L228-L232)), any non-sample personal flow (`!state.sample`) always renders `t.noBand` (`"No screening result"` / `"जाँच का नतीजा उपलब्ध नहीं"`).
   - In `guidance()` ([`frontend/src/views.js#L221-L226`](../frontend/src/views.js#L221-L226)), personal flows always display `t.personalResultTitle` (*"Your summary is ready"*) and `t.personalNext` (*"Share any concerns with an eye care professional..."*).
   - In `referralView()` ([`frontend/src/views.js#L275-L286`](../frontend/src/views.js#L275-L286)), `state.sample === "red" ? t.urgentClinic : t.clinic` is used, so personal flows always display `t.clinic` (`"Local eye clinic"`), even when urgent red-flag symptoms were reported.
3. **Passive Urgent Sidebar & UK-Specific NHS Link (`[VERIFIED]`):**
   - `urgent(t)` ([`frontend/src/views.js#L82-L85`](../frontend/src/views.js#L82-L85)) is rendered only as a passive `<aside class="side-notes side-safety">` on `questionView` and `resultView` (absent on `captureView`, `reviewView`, `prepareView`, `reportView`, and `referralView`).
   - `urgent(t)` hardcodes a UK NHS URL (`https://www.nhs.uk/conditions/vision-loss/`) with label `t.careSource` (`"Eye care guidance (NHS)"`), which is not region-appropriate for all target users (e.g., users in India).
4. **No `UNABLE TO ASSESS` State or Automated Photo Quality Gate (`[VERIFIED]`):**
   - Clicking `skip-photo` ([`frontend/src/app.js#L388-L391`](../frontend/src/app.js#L388-L391)) routes to `prepareView` and `resultView` with `"No screening result"` rather than an explicit `"UNABLE TO ASSESS"` state.
   - `photo.js` ([`frontend/src/photo.js#L14-L35`](../frontend/src/photo.js#L14-L35)) only checks file size (`<= 10 MB`), magic bytes (`JPEG`, `PNG`, `WebP`), and browser `image.decode()`. There is no automated check for blur, lighting/exposure, minimum resolution, occlusion, or anterior-eye presence; `reviewView` ([`frontend/src/views.js#L171-L187`](../frontend/src/views.js#L171-L187)) relies solely on a self-reported checkbox (`visible`).
5. **Missing Urgent Symptom Coverage (`[VERIFIED]`):**
   - Chemical exposure / splash has no dedicated question or choice in [`frontend/src/content.js#L266-L326`](../frontend/src/content.js#L266-L326) (only indirectly hinted at by `injury.yes`: *"Yes, or something got into my eye"*).
   - Other high-risk clinical contexts (contact lens wear with acute pain/redness, recent ocular surgery, sudden flashes/floaters/curtain) are not currently asked.

---

## 2. Current Questionnaire Inventory (`frontend/src/content.js`)

For clinical review, the exact current question IDs and choice keys in [`frontend/src/content.js#L266-L326`](../frontend/src/content.js#L266-L326) are:

| Question ID | Type | Prompt (`en`) | Choice Keys |
| :--- | :--- | :--- | :--- |
| `eye` | Single (`radio`) | *"Which eye is affected?"* | `left`, `right`, `both`, `unsure` |
| `symptoms` | Multi (`checkbox`, `none` exclusive) | *"What have you noticed?"* | `red`, `itch`, `water`, `lid`, `light`, `other`, `none` |
| `duration` | Single (`radio`) | *"When did it start?"* | `today`, `days`, `week`, `unsure` |
| `pain` | Single (`radio`) | *"How much does your eye hurt?"* | `none`, `mild`, `strong`, `unsure` |
| `vision` | Single (`radio`) | *"Has your vision changed?"* | `none`, `blur`, `sudden`, `unsure` |
| `injury` | Single (`radio`) | *"Was your eye injured recently?"* | `no`, `yes` (*"Yes, or something got into my eye"*), `unsure` |

---

## 3. Red-Flag Urgent Escalation Rules (Draft for Clinical Sign-Off)

> **Status:** `DRAFT FOR CLINICAL REVIEW` — Exact triggers, wording, and escalation thresholds require sign-off from clinical advisers before frontend implementation.

### 3.1 Immediate Urgent Escalation Triggers (Existing IDs)

Any of the following responses must trigger immediate `RED` urgent escalation:

| Trigger Condition | Current Field & Value | Clinical Rationale (Draft) |
| :--- | :--- | :--- |
| **Sudden vision loss** | `vision === "sudden"` | Potential acute sight-threatening emergency (e.g., retinal/vascular/optic nerve/corneal event). |
| **Severe eye pain** | `pain === "strong"` | Associated with acute angle-closure glaucoma, corneal ulcer/keratitis, scleritis, or intraocular inflammation. |
| **Eye injury / trauma / foreign body** | `injury === "yes"` | Risk of globe rupture, penetrating trauma, retained foreign body, or traumatic hyphema. |

### 3.2 Missing Urgent Triggers Requiring Questionnaire Additions

| Proposed Trigger | Current Gap in `content.js` | Proposed Frontend Change (for Clinical Review) |
| :--- | :--- | :--- |
| **Chemical exposure / splash** | Missing as a dedicated question/option (`injury.yes` only says *"something got into my eye"*). | Add a dedicated high-priority question (e.g., `chemical`: *"Did a chemical, cleaner, or liquid splash into your eye?"* with `yes`, `no`, `unsure` in `en` and `hi`), or elevate `chemical` before/alongside `injury`. If `yes`, display immediate eye-irrigation / emergency care instructions. |
| **Acute photophobia + severe redness/pain** | `symptoms` includes `light` (*"Discomfort in bright light"*), but no rule acts on combinations. | Escalate `symptoms.includes("light")` when paired with `symptoms.includes("red")` and/or `pain === "mild"`/`"strong"` (exact threshold for `RED` vs `YELLOW` to be confirmed by clinician). |
| **Contact lens wear with acute pain/redness** | Not asked in `content.js`. | Add optional/screening question on contact lens wear; if wearer reports pain, redness, or vision change, escalate due to *Acanthamoeba* / bacterial keratitis risk. |
| **Recent ocular surgery with acute symptoms** | Not asked in `content.js`. | Add question on recent eye surgery/procedure; acute pain, redness, or vision drop post-op requires urgent escalation (endophthalmitis risk). |
| **Sudden flashes, floaters, or visual curtain** | `vision` only has `blur` and `sudden` (*"Sudden loss of vision"*). | Add explicit option or sub-prompt under `vision` for sudden new flashes/floaters/shadow-curtain, triggering urgent evaluation. |

### 3.3 Mandatory Safety Behavior on Red-Flag Detection

Per `AURORA_Project_Handbook.pdf` (pp. 3, 13, 18) and [`docs/PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md):

1. **Immediate Bypass of Photo Capture & ML Inference:**
   - As soon as a user submits a red-flag answer (or completes the urgent-screen subset), the app must **immediately bypass `captureView`, `reviewView`, and any ML inference**.
   - Display explicit safety messaging: *"Do not delay urgent care to obtain an image."*
   - Explicitly note that a normal-looking external eye photo cannot rule out internal or sight-threatening disease.
2. **Trigger `RED` Urgent-Care Guidance:**
   - Assign `RED · Urgent concern` (`band-red`) in `resultView` and `reportView` (note: this is a deterministic symptom-rule escalation, **not** an ML prediction).
   - In `referralView`, set `providerType` to `t.urgentClinic` (`"Emergency eye care service"` / `"आपातकालीन नेत्र सेवा"`), never `"Local eye clinic"`.
3. **Region-Appropriate Emergency Instructions:**
   - Replace the hardcoded UK NHS link (`https://www.nhs.uk/conditions/vision-loss/`) with region-appropriate / configurable emergency guidance (e.g., local emergency eye hospital / emergency services such as `112` in India, or configurable deployment-region links) in both `en` and `hi`.
4. **Preserve Non-Blocking Report Export:**
   - Allow the user to view or download (`save-report`) their symptom summary to hand to emergency clinicians, without requiring extra steps that delay seeking care.

---

## 4. `UNABLE TO ASSESS` Outcome Specification

When no urgent red-flag override is triggered, the frontend must support an explicit `UNABLE TO ASSESS` outcome (distinct from `GREEN`, `YELLOW`, `RED`, and distinct from the current placeholder `"No screening result"`).

### 4.1 Triggers for `UNABLE TO ASSESS`

1. **Skipped Photo (`skip-photo`):** User chooses *"Continue without a photo"* when non-urgent assessment requires an anterior eye image.
2. **Client-Side or Server-Side Quality Gate Failure:** Image fails automated checks for:
   - Excessive blur / out-of-focus
   - Severe underexposure (too dark) or overexposure / flash glare
   - Low resolution below minimum required dimensions
   - Non-eye image or out-of-distribution (OOD) rejection
   - Severe occlusion (closed eye, hair, fingers, glasses glare covering iris/eyelids)
   - Corrupt or unreadable file
3. **Missing or Incomplete Required Symptom Answers:** Required symptom fields (`eye`, `symptoms`, `duration`, `pain`, `vision`, `injury`, plus any approved urgent additions) are missing or invalid.
4. **Excessive Model Uncertainty / Abstention:** Backend (`POST /screen`) returns `status: "unable_to_assess"` and `risk: null` (per Handbook p. 15) due to calibrated confidence below abstention threshold or OOD detection.
5. **Offline / Backend Unavailable:** When live screening requires a backend connection and the user is offline or the request fails/times out (per Handbook p. 16: clearly show screening is unavailable offline; never fabricate a result).

### 4.2 Required User-Facing Behavior

- **Explicit Status Display:** Render a clear, accessible `UNABLE TO ASSESS` badge/banner (`en` and `hi`) explaining *why* assessment could not be completed (e.g., photo skipped, image too blurry/dark, eye not clearly visible, or system uncertainty).
- **Actionable Recovery:**
  - If triggered by photo skip or quality-gate failure, provide specific retake guidance (e.g., *"Move to even lighting"*, *"Hold steady and frame one eye inside the guide"*) and a primary action to retake/upload a photo.
  - If capture is not possible or abstention persists, recommend routine or prompt clinician review based on non-urgent symptoms.
- **Strict Non-Fabrication Rule:** Never fall back to or fabricate a `GREEN` or `YELLOW` risk band when an image is missing, unusable, or uncertain.

---

## 5. Prohibition on Unvalidated Disease-Risk Scoring

Until all safety prerequisites are met and signed off, the frontend **must NOT**:

1. **Translate Raw Classifier Probabilities into Risk Bands:** Softmax scores from the Phase 4 baseline (or any uncalibrated model) must **never** be mapped directly to `GREEN` (*Low concern*) or `YELLOW` (*Needs review*), nor displayed to users as a disease probability or diagnosis (Handbook pp. 6, 13, 16).
2. **Use Unvalidated Symptom Heuristics for `GREEN`/`YELLOW`:** Do not implement ad-hoc client-side scoring rules to assign `GREEN` or `YELLOW` bands without clinical sign-off.
3. **Prerequisites for Enabling `GREEN`/`YELLOW` Bands:**
   - Dataset confounding (including the `41–89 px` `Normal` thumbnail shortcut documented in [`docs/PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md#L64-L67)) is resolved and externally evaluated on smartphone images;
   - Automated image quality gate and OOD/abstention checks are implemented and validated;
   - Model outputs are calibrated on validation data;
   - Clinician-approved triage rules combining symptoms, image evidence, and uncertainty are formally signed off (Handbook pp. 12–13).

Until then, non-urgent personal sessions without red flags must remain either `UNABLE TO ASSESS` (if photo/assessment is unavailable) or clearly labeled as an unassessed summary preview.

---

## 6. Implementation Boundary

- **Scope of This Document:** This file (`docs/FRONTEND_SAFETY_SPEC.md`) is a **specification for clinical and engineering review only**.
- **No Phase 4.3 Frontend Edits:** No files in `frontend/` (`frontend/src/*`, `frontend/index.html`, etc.) were modified on branch `fix/phase-4.3-engineering-reliability`.
- **Separate Branch & PR Required:** All frontend UI, questionnaire, red-flag routing, `UNABLE TO ASSESS`, and regional guidance changes must be implemented in a **separate frontend branch and PR** after clinical review and sign-off, without interfering with `fix/phase-4.3-engineering-reliability`.
