# Documentation

This directory contains project documentation, handover guides, technical reports, and architecture decision records (`decisions/`). Note that `AURORA_Project_Handbook.pdf` also lives at the repository root.

## Project Context, Status & Handover (Phase 4.1)

- `PROJECT_CONTEXT.md`: Mission, target screening journey, dataset provenance, `Normal` resolution confounding, and environment policies.
- `CURRENT_STATUS.md`: Evidence-tagged status of git branch divergence (`stabilize/phase-4.1-repo-handover` vs. `origin/main`), ML baseline (including the `MobileNetV3-Large` trainable-head clarification for `model_baseline_report.md`), frontend/backend gaps, and known bugs.
- `ROADMAP.md`: Phased roadmap from Phase 4.1 stabilization through Phase 5–7 hardening and validation.
- `ENGINEERING_HANDOVER.md`: Day-one environment setup, verified CLI commands, `origin/main` merge instructions, and bug backlog.
- `DECISION_LOG.md`: Chronological record of project decisions and documented report corrections.

## Technical Reports & Decisions

- `dataset_review.md`: Phase 1 refinement evaluation of additional candidate anterior eye datasets.
- `eda_report.md`: Complete Exploratory Data Analysis (EDA) report for AURORA's primary anterior eye dataset and ODIR-5K baseline reference.
- `data_cleaning_report.md`: Data cleaning, duplicate/augmentation isolation, and leakage-free 70/15/15 split report.
- `data_balance_strategy.md`: Class imbalance analysis and training-time mitigation recommendations.
- `preprocessing_report.md`: Preprocessing pipeline architecture, verification results, limitations, and next steps.
- `model_baseline_report.md`: Phase 4 baseline `MobileNetV3-Large` architecture, training configuration, evaluation metrics, limitations, and Phase 5 recommendations *(see `CURRENT_STATUS.md` / `DECISION_LOG.md` for the trainable `classifier[0..3]` clarification)*.
- `decisions/`: Architecture Decision Records (ADRs).
