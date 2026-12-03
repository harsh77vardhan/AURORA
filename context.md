# Aurora repository context

Updated 4 December 2026. Start here when resuming or handing off Aurora.

## What Aurora is

AURORA stands for Automated Unified Retinal & Ocular Recognition Assistant. Its target workflow begins with a smartphone photo of the **front of one eye**. The research plan adds quality and domain checks, experimental classification of anterior eye patterns, and plain language screening guidance after validation. See the [project README](README.md) and [dataset decision](docs/decisions/ADR-001-dataset-selection.md).

## What is in this delivery

The hackathon MVP is a static, installable PWA in [`frontend/`](frontend/README.md). It demonstrates **Capture → Quality check → Preview** with a bundled synthetic photo or a user-selected photo. Capture supports native mobile camera selection, a file picker, and drag and drop. The browser verifies file signatures, decodes the image, and checks file size and resolution. The capture checklist covers framing, light, and blur for human review.

The sample shows a scripted review outcome. A personal photo gets a technical capture status only. The PWA runs independently of the Python research model. In a secure browser context, the service worker precaches the app shell and demo assets, including the synthetic sample. Users can run the same demo offline after an initial successful visit.

The sample image at `frontend/assets/sample-eye.webp` was generated with built-in ImageGen, then resized and compressed. The prompt requested a photorealistic macro photograph of one open eye, a slate green iris near the right side, a dark left side for the headline, and no text or graphic overlays. It serves as a demo fixture.

## Start the demo

Run from the repository root:

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). Use **Try sample scan → View preview** for the quickest walkthrough. The [frontend guide](frontend/README.md) covers device access, verification, offline use, and refreshing cached builds.

## Where to look

| Path | Purpose |
| --- | --- |
| `frontend/index.html`, `frontend/src/styles.css` | Screen markup, typography, and responsive layout |
| `frontend/src/app.js` | Capture, validation, preview, image lifetime, and install flow |
| `frontend/manifest.webmanifest`, `frontend/sw.js` | PWA metadata, icon entries, and offline app shell |
| `backend/` | Placeholder for a future inference API |
| `configs/dataset_config.yaml`, `configs/preprocessing_config.yaml` | Dataset roles and preprocessing settings |
| `src/aurora/data/`, `scripts/prepare_dataset.py` | Data loading and transforms, cleaning, duplicate isolation, and split preparation |
| `docs/`, `reports/` | EDA, preprocessing, dataset decisions, and evaluation evidence |
| `scripts/`, `tests/` | Research entry points and Python tests |

## Dependencies and research baseline

- **Frontend.** Modern browser with JavaScript. Python 3 serves files for local development. Node.js is optional for syntax checks. The demo needs no package install, keys, model files, downloads, or backend.
- **Research.** Use the root `requirements.txt` and `requirements-dev.txt` for the Python pipeline. Dataset download scripts require Kaggle credentials. The tracked data pipeline includes EDA, duplicate and augmentation-aware cleaning, and 70/15/15 splits.
- **Primary modality.** `orvile/eye-diseases-classification` contains external eye photographs for Cataract, Conjunctivitis, Eyelid, Normal, and Uveitis. See the ADR for provenance and license.
- **Retinal reference.** ODIR-5K contains fundus photos and is kept for baseline experimentation. It is excluded from the smartphone anterior eye pipeline.
- **Local work at handoff.** The original checkout also had a separate MobileNetV3-Large baseline in progress, including `scripts/predict.py`, `configs/training_config.yaml`, `src/aurora/models/`, and `docs/model_baseline_report.md`. Those paths may be absent from a fresh clone until the research work is committed. The report describes a two-epoch frozen-backbone run with uncalibrated scores, weaker Uveitis recall, and possible image resolution shortcuts for the Normal class.

## Boundaries

- Keep personal eye images, credentials, raw datasets, and checkpoints out of demo commits and static deployments. Use the synthetic fixture when presenting the workflow.
- Keep personal images local to the tab. Avoid adding uploads, persistence, external fonts, or analytics to the offline demo without a project decision.
- Do not use the demo to diagnose, clear, or triage a person. The gate checks format, decoding, byte size, and dimensions. Automatic blur, lighting, and eye detection are future work.
- Keep source labels on example results. Do not present model scores as calibrated clinical risks.
- Keep ODIR-5K separate from the primary dataset and keep augmented or duplicate samples from leaking across splits.

## Next steps

1. Review and commit the research baseline separately. Preserve the current data splits and document the checkpoint and inference entry point.
2. Measure model performance on consented smartphone captures, including high-resolution healthy eyes, the underrepresented Uveitis class, and non-eye images. Add automatic quality checks and confidence calibration before connecting an inference response to the UI.
3. Define the backend request and response, including retake and unsupported-image outcomes. Keep the offline sample route available for judging and verify camera capture and installation on real Android and iOS devices.
