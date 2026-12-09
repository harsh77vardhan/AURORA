# Models

This directory stores model artifact metadata and local model checkpoints:

- `artifact_manifest.json`: Version-controlled provenance manifest recording the baseline architecture (`mobilenet_v3_large`), parameter counts (`4,208,437` total / `1,236,485` trainable), dataset version (`odir_excluded_eye_diseases_clean_v1`), training configuration reference, verified test metrics, and exact byte sizes and SHA-256 checksums for preserved local checkpoints.
- `checkpoints/`: Local training checkpoints (`best_model.pt`, `last_model.pt`) containing model, optimizer, and scheduler state dicts, class mapping, training history, and metadata for evaluation, inference, or resuming training.
- `trained/`: Local exported best-performing baseline model artifact (`aurora_mobilenet_v3_large_baseline.pt`, exported from `best_model.pt`).

## Preserved Local Baseline Artifacts

| Artifact Path | Role | Size (bytes) | SHA-256 |
| :--- | :--- | ---: | :--- |
| `models/checkpoints/best_model.pt` | Best validation checkpoint (Epoch 2, `val_loss=0.4934`) | `26,934,037` | `3e4eceb83c159f9ae38ff4117f89b141f24d00ae30d0a0f5dc113395afdcf368` |
| `models/checkpoints/last_model.pt` | Final epoch checkpoint (Epoch 2) | `26,934,037` | `8344b800b94f2c8d1a41f5f3582b04b90a2bec5cfad5f9e21dc4a76d3c15e40b` |
| `models/trained/aurora_mobilenet_v3_large_baseline.pt` | Exported baseline checkpoint (copy of `best_model.pt`) | `26,934,037` | `3e4eceb83c159f9ae38ff4117f89b141f24d00ae30d0a0f5dc113395afdcf368` |

## Repository Storage Policy

**Checkpoint and model weight binaries (`.pt`, `.pth`, `.onnx`, `.tflite`, `.ckpt`, `.safetensors`, `.h5`) are never committed to the public Git repository.** They are preserved locally on disk and excluded from Git via `.gitignore` (`models/checkpoints/*`, `models/trained/*`, `*.pt`), while `.gitkeep` files preserve the directory structure and `models/artifact_manifest.json` records reproducible metadata and checksums.
