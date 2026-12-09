# Source (`src`)

This directory contains the installable Python package `aurora/` housing the core application modules:

- `aurora/data/`: Configuration-driven dataset loaders, image transforms (`EnsureRGB`, `LetterboxResize`, train/eval pipelines), and CPU-ready PyTorch DataLoader utilities.
- `aurora/models/`: Baseline transfer-learning model builders (`MobileNetV3-Large`, `EfficientNet-B0`, `ResNet18`), losses, metrics, trainer, evaluator, and inference utilities.
