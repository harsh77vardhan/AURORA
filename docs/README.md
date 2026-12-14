# Documentation

This directory contains project documentation, handover guides, technical reports, and architecture decision records (`decisions/`). Note that `AURORA_Project_Handbook.pdf` also lives at the repository root.

## Project Context, Status & Handover (Phase 4.1)

- `PROJECT_CONTEXT.md`: Mission, target screening journey, dataset provenance, `Normal` resolution confounding, and environment policies.
- `CURRENT_STATUS.md`: Evidence-tagged status of the integrated repository (`integrate/phase-4.1-and-public-data`), ML baseline (including the `MobileNetV3-Large` trainable-head clarification for `model_baseline_report.md`), `v1` public-data pipeline, frontend/backend gaps, and known bugs.
- `ROADMAP.md`: Phased roadmap from Phase 4.1/4.2 stabilization and integration through Phase 5–7 hardening and validation.
- `ENGINEERING_HANDOVER.md`: Day-one environment setup, verified CLI commands, `v1` public-data materialization notes, and bug backlog.
- `DECISION_LOG.md`: Chronological record of project decisions and documented report corrections.
- `DATASET_BIAS_REPORT.md`: Phase 4.3 non-medical metadata/shortcut-bias investigation across baseline, `v1`, high-res, and resolution-balanced splits.
- `CONFOUNDING_MITIGATION_REPORT.md`: Phase 4.4 empirical evaluation of cropping, masking, resolution matching, JPEG normalization, and training-time blur/jitter mitigations.
- `CANDIDATE_DATASET_VARIANTS.md`: Six versioned experimental candidate dataset manifests (`reports/candidate_datasets/v1/variants/`), counts, and limitations.
- `ENVIRONMENT_REPRODUCIBILITY.md`: `.venv` Python/package versions, `pytest` marker separation (`unit`/`integration`/`smoke`), and test count history.
- `GPU_TRAINING_WORKFLOW.md`: Reproducible Colab/Kaggle two-stage GPU training guide (`scripts/run_gpu_training_pipeline.py`, `notebooks/aurora_gpu_training.ipynb`).
- `CROSS_AGENT_INTEGRATION_PLAN.md`: PR #3 (`feature/image-quality-assessment`) conflict analysis, Muse Phase 5.1 notes, and fail-closed interface contracts.
- `FRONTEND_SAFETY_SPEC.md`: Clinician-reviewable draft safety specification for urgent-symptom escalation and `UNABLE TO ASSESS` outcomes.
- `SYSTEM_ARCHITECTURE.md`: End-to-end 11-stage screening pipeline, fail-closed adapter contracts, and REST API design.
- `DEPLOYMENT_GUIDE.md`: Local FastAPI/PWA startup, Docker Compose, environment variables, and CPU deployment guardrails.
- `handoffs/ROUND_4_ANTIGRAVITY.md`: Round 4 Antigravity handover (stages A–J, verified endpoints, dependencies, and next steps).
- `learning/PHASE_4_4_GUIDE.md`: Beginner-friendly AIML student handover guide and practical exercises.
- `learning/ROUND_4_BACKEND_GUIDE.md`: Beginner-friendly FastAPI, multipart upload, `weights_only=True`, and fail-closed safety guide.

## Technical Reports & Decisions

- `dataset_review.md`: Phase 1 refinement evaluation of additional candidate anterior eye datasets.
- `eda_report.md`: Complete Exploratory Data Analysis (EDA) report for AURORA's primary anterior eye dataset and ODIR-5K baseline reference.
- `data_cleaning_report.md`: Data cleaning, duplicate/augmentation isolation, and leakage-free 70/15/15 split report.
- `data_balance_strategy.md`: Class imbalance analysis and training-time mitigation recommendations.
- `preprocessing_report.md`: Preprocessing pipeline architecture, verification results, limitations, and next steps.
- `model_baseline_report.md`: Phase 4 baseline `MobileNetV3-Large` architecture, training configuration, evaluation metrics, limitations, and Phase 5 recommendations *(see `CURRENT_STATUS.md` / `DECISION_LOG.md` for the trainable `classifier[0..3]` clarification)*.
- `decisions/`: Architecture Decision Records (ADRs).
