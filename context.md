# Aurora repository context

Updated 4 December 2026. Start here when resuming or handing off Aurora. For full persistent project context, verified status, git branch reconciliation, and contributor rules, also read [AGENTS.md](AGENTS.md), [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md), and [docs/ENGINEERING_HANDOVER.md](docs/ENGINEERING_HANDOVER.md).

> **Integration Status:** On `feature/round-4-backend-integration` (branched from merged `main` `a39f414`), the bilingual PWA (`frontend/`), Phase 4 ML baseline (`src/aurora/models/`), `v1` public-data audit pipeline (`src/aurora/public_data/`), and Round 4 FastAPI backend + deterministic safety router (`backend/app/`, `configs/safety_rules.yaml`, `frontend/src/{api,config,safety}.js`) are integrated in one repository.

## What Aurora is

AURORA stands for Automated Unified Retinal & Ocular Recognition Assistant. Its target workflow begins with a smartphone photo of the **front of one eye**. The research plan adds quality and domain checks, experimental classification of anterior eye patterns, and plain language screening guidance after validation. See the [project README](README.md) and [dataset decision](docs/decisions/ADR-001-dataset-selection.md).

## What is in this delivery

The redesign is a static, installable PWA in [`frontend/`](frontend/README.md). It provides an English and Hindi guided check with six symptom questions, browser camera or local photo selection, manual review or a photo skip, summary, report, and referral preview. A draft stays in tab memory while navigating, including when opening a separate sample. Refreshing or clearing the check discards it.

Photo handling verifies the file signature and decoding, with a 10 MB file limit. The person using the app confirms eye visibility. The frontend has no automated photo usability model and uses no dimension threshold. The three fictional cases demonstrate green, yellow, and red with preset symptoms, a synthetic photo, and scripted guidance. The personal flow produces a summary without assigning risk. Referral providers and booking remain placeholders.

The service worker caches a fixed list of public shell files and the synthetic demo asset. No answers, photo blobs, or reports go into persistent storage or a network request. The app and examples work offline after a successful visit. The sample image at `frontend/assets/sample-eye.webp` is a synthetic close-up generated for the initial MVP and reused here.

## Start the demo

Run from the repository root:

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). Use **Explore sample results → choose a case → View guidance** for the quickest walkthrough, or **Start eye check** for the full flow. The [frontend guide](frontend/README.md) covers device access, verification, offline use, and refreshing cached builds.

## Where to look

| Path | Purpose |
| --- | --- |
| `frontend/index.html`, `frontend/src/styles.css` | Screen markup, typography, and responsive layout |
| `frontend/src/app.js` | Tab session, navigation, camera lifecycle, and install flow |
| `frontend/src/content.js`, `frontend/src/views.js` | Bilingual copy, question and sample definitions, and reusable view components |
| `frontend/src/photo.js` | Local file checks, video constraints, and frame capture |
| `frontend/src/api.js`, `frontend/src/config.js`, `frontend/src/safety.js` | Backend API client (`XMLHttpRequest` progress), runtime `apiBaseUrl` config, and offline red-flag evaluation |
| `frontend/manifest.webmanifest`, `frontend/sw.js` | PWA metadata, icon entries, and offline app shell |
| `backend/app/`, `backend/tests/` | FastAPI screening & quality-gate service, fail-closed adapters, and backend tests |
| `configs/safety_rules.yaml` | Externalized urgent red-flag rules and bilingual (`en`/`hi`) guidance (`DRAFT_FOR_CLINICAL_REVIEW`) |
| `configs/dataset_config.yaml`, `configs/preprocessing_config.yaml` | Dataset roles and preprocessing settings |
| `src/aurora/data/`, `scripts/prepare_dataset.py` | Data loading and transforms, cleaning, duplicate isolation, and split preparation |
| `docs/`, `reports/` | EDA, preprocessing, dataset decisions, and evaluation evidence |
| `scripts/`, `tests/` | Research entry points and Python tests |

## Dependencies and research baseline

- **Frontend.** Modern browser with JavaScript. Python 3 serves files for local development. Node.js is optional for syntax checks. The demo needs no package install, keys, model files, downloads, or backend.
- **Research.** Use the root `requirements.txt` and `requirements-dev.txt` for the Python pipeline. Dataset download scripts require Kaggle credentials. The tracked data pipeline includes EDA, duplicate and augmentation-aware cleaning, and 70/15/15 splits.
- **Primary modality.** `orvile/eye-diseases-classification` contains external eye photographs for Cataract, Conjunctivitis, Eyelid, Normal, and Uveitis. See the ADR for provenance and license.
- **Retinal reference.** ODIR-5K contains fundus photos and is kept for baseline experimentation. It is excluded from the smartphone anterior eye pipeline.
- **Local work at handoff (now preserved on `stabilize/phase-4.1-repo-handover`).** The Phase 4 `MobileNetV3-Large` baseline (`scripts/predict.py`, `scripts/train_baseline.py`, `scripts/evaluate_model.py`, `configs/training_config.yaml`, `src/aurora/models/`, `models/artifact_manifest.json`, and `docs/model_baseline_report.md`) is preserved on `stabilize/phase-4.1-repo-handover` (branched from local `main` `b976e3d`). It is a two-epoch CPU baseline with frozen `features` and trainable `classifier[0..3]` (`1,236,485` trainable parameters), uncalibrated scores, weaker `Uveitis` recall (`64.29%`), and `Normal`-class thumbnail-resolution shortcuts (`100%` `41–89 px`).

## Boundaries

- Keep personal eye images, credentials, raw datasets, and checkpoints out of demo commits and static deployments. Use the synthetic fixture when presenting the workflow.
- Keep personal images local to the tab. Avoid adding uploads, persistence, external fonts, or analytics to the offline demo without a project decision.
- Do not use the demo to diagnose, clear, or triage a person. File checks cover format, decoding, and byte size. People review the photo themselves. Automatic blur, lighting, and eye detection are future work.
- Keep source labels on example results. Do not present model scores as calibrated clinical risks.
- Keep ODIR-5K separate from the primary dataset and keep augmented or duplicate samples from leaking across splits.

## Next steps

1. Review and commit the research baseline separately. Preserve the current data splits and document the checkpoint and inference entry point.
2. Measure model performance on consented smartphone captures, including high-resolution healthy eyes, the underrepresented Uveitis class, and non-eye images. Add automatic quality checks and confidence calibration before connecting an inference response to the UI.
3. Define a validated backend request and response, including retake and unsupported-image outcomes. Validate both language variants with intended users. Verify camera capture and installation on real Android and iOS devices. Provider lookup and referrals need a real service and regional review before use.

## Questionnaire audio and report handoff

The updated frontend includes offline recordings for all six questions in both languages. Playback is opt-in, restricted to the questionnaire and controlled by `frontend/src/question-audio.js`. The clips use separate English and Hindi Google Translate speech recordings, spaced choices, and normalized volume. The slower playback control preserves pitch. See the frontend guide for voice provenance. When changing a prompt or its choices, regenerate its English and Hindi MP3s and bump the service-worker cache version. Both personal and sample reports support explicit text download. Personal reports also support editing answers and returning to the report with photo status preserved. Downloaded reports live in the user's downloads folder independently of the session. See the frontend guide for audio provenance and behavior.
