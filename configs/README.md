# Configs

This directory stores YAML configuration files for datasets, preprocessing, and model training.

- `dataset_config.yaml`: Dual-dataset configuration defining `datasets.baseline` (ODIR-5K) and `datasets.primary` (`orvile/eye-diseases-classification`).
- `preprocessing_config.yaml`: Configuration-driven image sizing, normalization, training-only augmentation, and DataLoader settings for `src/aurora/data/`.
- `training_config.yaml`: Configuration for transfer learning (`MobileNetV3-Large`), optimizer (`AdamW`), scheduler (`CosineAnnealingLR`), early stopping, checkpoints, and evaluation outputs.
