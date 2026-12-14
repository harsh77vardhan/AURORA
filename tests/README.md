# Tests

This directory contains unit and integration tests for the AURORA codebase:

- `test_preprocessing.py`: Tests for configuration loading, RGB/letterbox transforms, and DataLoader split counts/batch shapes.
- `test_models.py`: Tests for model building, backbone freezing, forward pass, metrics, early stopping, micro training, checkpoint reloading, and batch inference.
- `test_intake_audit.py`: Synthetic-fixture tests for incoming clinical/reference image auditing, perceptual/pixel deduplication, and review integrity checks.
- `test_public_data_pipeline.py`: Synthetic-fixture tests for pinned public-data acquisition, safe ZIP extraction, cross-source deduplication, research splits, and CPU batch verification.
- `test_shortcut_bias.py`: Synthetic-fixture tests for non-medical shortcut-bias feature extraction, resolution-balanced sampling, and baseline evaluation.
- `test_candidate_manifests.py`: Synthetic-fixture tests for candidate dataset variant filtering, zero cross-split leakage, and deterministic resolution balancing.
- `test_gpu_training_workflow.py`: Synthetic CPU smoke tests for the two-stage GPU training pipeline (`--smoke-test`), binary sensitivity/specificity metrics, class weights, and notebook JSON validity.
- `test_eye_localization_dataset.py`: Synthetic-fixture unit tests for eye localization v1 exact deduplication, group-split isolation, JSONL schema validation, and cross-split leakage detection.
