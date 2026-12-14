"""Compare three technical quality routes on deterministic procedural fixtures."""

import json
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from aurora.quality.config import QualityConfig
from aurora.quality.detector.data import prepare_image
from aurora.quality.eligibility import quality_problems
from aurora.quality.learned import (
    AdvisoryQualityPredictor,
    TechnicalQualityModel,
    quality_loss,
    quality_targets,
    technical_defect_comparison,
)
from aurora.quality.quality_metrics import measure


def fixtures(groups):
    for group in groups:
        rng = np.random.default_rng(group)
        height, width = 96, 112
        pixels = rng.integers(55, 210, size=(height, width), dtype=np.uint8)
        original = Image.fromarray(pixels)
        for blur, exposure in ((False, False), (True, False), (False, True), (True, True)):
            photo = original.filter(ImageFilter.GaussianBlur(3)) if blur else original
            photo = ImageEnhance.Brightness(photo).enhance(0.17) if exposure else photo
            target = quality_targets({
                "synthetic": True, "annotation_method": "synthetic_recipe",
                "blur_type": "defocus" if blur else "none",
                "exposure_issue": "underexposed" if exposure else "none",
            })
            yield photo, target


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cnn = TechnicalQualityModel()
    train = list(fixtures(range(10, 18)))
    validate = list(fixtures(range(100, 104)))
    inputs = torch.stack([prepare_image(image, cnn.image_size)[0] for image, _ in train])
    targets = torch.stack([target for _, target in train])
    optimizer = torch.optim.AdamW(cnn.parameters(), lr=0.003)
    losses = []
    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        loss = quality_loss(cnn(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    predictor = AdvisoryQualityPredictor(cnn, supported_heads={"blur", "exposure"})
    config = QualityConfig()
    counts = {
        arm: {label: Counter(dict.fromkeys(("TP", "FP", "TN", "FN"), 0))
              for label in ("blur", "exposure")}
        for arm in ("heuristic", "learned", "hybrid")
    }
    timings = []
    predictor(validate[0][0])
    for image, truth in validate:
        start = perf_counter()
        scores = predictor(image)
        timings.append((perf_counter() - start) * 1000)
        heuristic = quality_problems(measure(image, config.analysis_max_side), config)
        for arm, predictions in technical_defect_comparison(heuristic, scores).items():
            for index, (name, prediction) in enumerate(predictions.items()):
                key = ("T" if prediction == bool(truth[index].item()) else "F") + ("P" if prediction else "N")
                counts[arm][name][key] += 1
    print(json.dumps({
        "provenance": "procedural grayscale textures with explicit Gaussian blur and exposure recipes",
        "training_images": len(train), "training_groups": 8, "validation_images": len(validate),
        "validation_groups": 4, "optimization_steps": len(losses), "seed": 42,
        "first_loss": losses[0], "last_loss": losses[-1], "threshold": 0.5,
        "parameters": sum(parameter.numel() for parameter in cnn.parameters()),
        "predictor_latency_ms_median": median(timings),
        "technical_confusion_counts": counts,
    }, indent=2))


if __name__ == "__main__":
    main()
