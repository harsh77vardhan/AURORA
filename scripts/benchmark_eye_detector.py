"""Measure the Phase 6.2 CPU prediction path with synthetic images and random weights."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageDraw, __version__ as pillow_version
import torch
from torchvision import __version__ as torchvision_version

from aurora.quality import assess_image
from aurora.quality.detector.data import prepare_image
from aurora.quality.detector.inference import LearnedEyeDetector, save_checkpoint
from aurora.quality.detector.model import DetectorConfig, EyeLocalizationModel


def measure(call, repeats, warmups=0):
    for _ in range(warmups):
        call()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        times.append((perf_counter() - start) * 1000)
    times.sort()
    return {
        "n": len(times),
        "median_ms": median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
    }


def fixture(size):
    width, height = size
    image = Image.new("RGB", size, (80, 90, 105))
    draw = ImageDraw.Draw(image)
    draw.rectangle((width // 8, height // 8, width // 2, height // 2), fill=(225, 180, 160))
    draw.ellipse((width // 3, height // 3, 2 * width // 3, 2 * height // 3), fill=(25, 40, 60))
    return image


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


@torch.inference_mode()
def run_benchmark(scratch, image_size, repeats, warmups):
    torch.set_num_threads(1)
    torch.manual_seed(62)
    config = DetectorConfig(image_size=image_size)
    model = EyeLocalizationModel(config).eval()
    model_path = scratch / "synthetic.pt"
    expected = save_checkpoint(model_path, model, data_kind="synthetic")

    def load_adapter():
        detector = LearnedEyeDetector(model_path, expected_sha256=expected, allow_synthetic=True)
        if not detector.available:
            raise RuntimeError("the synthetic benchmark checkpoint failed verification")
        return detector

    detector = load_adapter()
    load_time = measure(load_adapter, repeats=5, warmups=1)
    tensor = torch.zeros((1, 3, image_size, image_size), dtype=torch.float32)
    forward_only = measure(lambda: model(tensor), repeats, warmups)
    results = {}
    for size in ((512, 512), (1463, 1269), (4032, 3024)):
        image = fixture(size)
        file = scratch / f"synthetic-{size[0]}x{size[1]}.jpg"
        image.save(file, quality=90)
        assessed = assess_image(file, detector=detector)
        results[file.stem] = {
            "dimensions": size,
            "encoded_bytes": file.stat().st_size,
            "eye_status": assessed.eye_status,
            "quality_status": assessed.status,
            "letterbox_and_tensor": measure(lambda: prepare_image(image, image_size), repeats, warmups),
            "adapter_on_decoded_rgb": measure(lambda: detector(image), repeats, warmups),
            "end_to_end_quality": measure(
                lambda: assess_image(file, detector=detector), repeats, warmups,
            ),
        }

    return {
        "provenance": "procedural RGB images and random MobileNet weights, seed 62",
        "device": "CPU",
        "cpu_model": cpu_model(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pillow": pillow_version,
        "torch": str(torch.__version__),
        "torchvision": torchvision_version,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "model_input_size": image_size,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_bytes": model_path.stat().st_size,
        "checkpoint_load": load_time,
        "raw_forward": forward_only,
        "images": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("--repeats must be positive and --warmups must be nonnegative")
    with TemporaryDirectory(prefix="aurora-detector-benchmark-") as directory:
        torch.set_num_interop_threads(1)
        result = run_benchmark(Path(directory), args.image_size, args.repeats, args.warmups)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
