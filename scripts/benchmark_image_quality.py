"""Measure AURORA quality checks on a small, offline feasibility collection."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import new as digest
from importlib.metadata import PackageNotFoundError, distribution
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from aurora.quality import QualityConfig, assess_image
from aurora.quality.eye_detection import OpenCVEyeDetector
from aurora.quality.image_validation import decode_image
from aurora.quality.quality_metrics import measure


# Commons publishes SHA-1 for the JPEGs. The scikit-image v0.25.2 registry
# publishes SHA-256 for the PNGs. Acquisition and licenses are in the report.
PUBLIC_HASHES = {
    "phone-eye.jpg": ("sha1", "7bb372d3070cc4511d2b94af3a1a019a927ca12a"),
    "macro-eye.jpg": ("sha1", "b7123bde35cfe2d8a2da81d7b758a371870675ca"),
    "closed-eye.jpg": ("sha1", "a076e2344d2ed42e2bf3a0280015aad85531ceaf"),
    "astronaut.png": (
        "sha256", "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    ),
    "coffee.png": (
        "sha256", "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
    ),
}


@dataclass(frozen=True)
class Fixture:
    name: str
    path: Path
    provenance: str
    reference: str


def verify_sources(fixture_dir):
    hashes = {}
    for name, (algorithm, expected) in PUBLIC_HASHES.items():
        payload = (fixture_dir / name).read_bytes()
        if digest(algorithm, payload).hexdigest() != expected:
            raise ValueError(f"{name} does not match the published {algorithm} checksum")
        hashes[name] = digest("sha256", payload).hexdigest()
    return hashes


def horizontal_smear(image):
    pixels = np.array(image)
    padded = np.pad(pixels, ((0, 0), (12, 12), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 25, axis=1)
    return Image.fromarray(windows.mean(axis=-1, dtype=np.float32).astype(np.uint8))


def make_fixtures(public, scratch):
    fixtures = [
        Fixture("clear_phone_eye", public / "phone-eye.jpg", "authentic", "eligible"),
        Fixture("clear_macro_eye", public / "macro-eye.jpg", "authentic", "eligible"),
        Fixture("closed_eye_superior_view", public / "closed-eye.jpg", "authentic", "retake"),
        Fixture("full_face", public / "astronaut.png", "authentic", "retake"),
        Fixture("sharp_coffee", public / "coffee.png", "authentic", "reject"),
    ]
    with Image.open(public / "phone-eye.jpg") as source:
        phone = ImageOps.exif_transpose(source).convert("RGB")
    width, height = phone.size
    moderate = ImageEnhance.Brightness(phone).enhance(0.86)
    obstruction = phone.copy()
    ImageDraw.Draw(obstruction).rectangle(
        (width // 3, height // 4, 2 * width // 3, 3 * height // 4),
        fill=(30, 30, 30),
    )
    glare = phone.copy()
    ImageDraw.Draw(glare).ellipse(
        (width // 3, height // 3, 2 * width // 3, 2 * height // 3),
        fill="white",
    )
    checkerboard = Image.new("RGB", (512, 512), (34, 34, 34))
    draw = ImageDraw.Draw(checkerboard)
    for x in range(0, 512, 32):
        for y in range(0, 512, 32):
            if (x // 32 + y // 32) % 2:
                draw.rectangle((x, y, x + 31, y + 31), fill=(219, 219, 219))

    generated_images = [
        ("moderate_blur_dim", moderate.filter(ImageFilter.GaussianBlur(0.8)), "eligible"),
        ("low_resolution", phone.resize((128, 111), Image.Resampling.LANCZOS), "retake"),
        ("defocus_simulation", phone.filter(ImageFilter.GaussianBlur(12)), "retake"),
        ("motion_simulation", horizontal_smear(phone), "retake"),
        ("dark", ImageEnhance.Brightness(phone).enhance(0.15), "retake"),
        ("overexposed", ImageEnhance.Brightness(phone).enhance(4), "retake"),
        ("partial_eye", phone.crop((0, 0, width * 45 // 100, height)), "retake"),
        ("obstructed", obstruction, "retake"),
        ("glare_simulation", glare, "retake"),
    ]
    for name, image, reference in generated_images:
        path = scratch / f"{name}.png"
        image.save(path)
        fixtures.append(Fixture(name, path, "synthetic derivative of phone-eye.jpg", reference))

    sharp_negative = scratch / "checkerboard.png"
    checkerboard.save(sharp_negative)
    unsupported = scratch / "unsupported.gif"
    checkerboard.save(unsupported)
    invalid = scratch / "invalid.jpg"
    invalid.write_bytes(b"This fixture contains no photo.")
    fixtures.extend([
        Fixture("sharp_checkerboard", sharp_negative, "procedural synthetic", "reject"),
        Fixture("unsupported_gif", unsupported, "procedural synthetic", "reject"),
        Fixture("invalid_jpeg", invalid, "procedural synthetic", "reject"),
    ])

    large_eye = scratch / "phone-sized-12mp.jpg"
    ImageOps.fit(phone, (4032, 3024), method=Image.Resampling.LANCZOS).save(
        large_eye, quality=90,
    )
    return fixtures, [
        public / "astronaut.png", public / "phone-eye.jpg", public / "macro-eye.jpg", large_eye,
    ]


def outcome_counts(rows, mode):
    counts = Counter(row[mode]["status"] for row in rows)
    return {
        "status_counts": {s: counts[s] for s in ("ACCEPT", "RETAKE", "REJECT", "UNCERTAIN")},
        "false_accept": sum(
            row["reference"] != "eligible" and row[mode]["status"] == "ACCEPT" for row in rows
        ),
        "false_reject": sum(
            row["reference"] == "eligible" and row[mode]["status"] == "REJECT" for row in rows
        ),
        "eligible_held": sum(
            row["reference"] == "eligible" and row[mode]["status"] != "ACCEPT" for row in rows
        ),
        "expected_retake_returned": sum(
            row["reference"] == "retake" and row[mode]["status"] == "RETAKE" for row in rows
        ),
    }


def timed(call, *args, **kwargs):
    start = perf_counter()
    output = call(*args, **kwargs)
    return output, (perf_counter() - start) * 1000


def latency(values):
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "median_ms": median(ordered),
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def peak_rss_mib():
    if sys.platform == "linux":
        # VmHWM reflects this image of the cold process after exec.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    if sys.platform == "darwin":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    return None


def sized_dependency(name):
    try:
        package = distribution(name)
    except PackageNotFoundError:
        return None
    return {
        "version": package.version,
        "installed_file_bytes": sum(
            entry.size for entry in (package.files or ()) if entry.size is not None
        ),
    }


def detector_for(model):
    detector = OpenCVEyeDetector(model)
    if not detector.available:
        raise RuntimeError("the experimental OpenCV cascade is unavailable")
    import cv2

    cv2.setNumThreads(1)
    return detector


def cold_worker(model, path, config):
    detector, init_ms = timed(detector_for, model)
    result, first_assess_ms = timed(assess_image, path, config, detector)
    return {
        "detector_init_ms": init_ms,
        "first_assess_ms": first_assess_ms,
        "status": result.status,
        "peak_rss_mib": peak_rss_mib(),
    }


def cold_benchmark(args, path):
    records = []
    for _ in range(args.cold_repeats):
        process, elapsed = timed(
            subprocess.run,
            [
                sys.executable, __file__, "--model", str(args.model),
                "--config", str(args.config), "--cold-worker", str(path),
            ],
            capture_output=True, text=True,
        )
        if process.returncode:
            raise RuntimeError(process.stderr.strip() or "cold worker failed")
        record = json.loads(process.stdout)
        record["process_wall_ms"] = elapsed
        records.append(record)
    summary = {
        label: latency([record[label] for record in records])
        for label in ("detector_init_ms", "first_assess_ms", "process_wall_ms")
    }
    summary["max_peak_rss_mib"] = max(
        (record["peak_rss_mib"] for record in records if record["peak_rss_mib"] is not None),
        default=None,
    )
    return summary


def warm_benchmark(path, config, detector, repeats):
    image = decode_image(path, config)
    operations = {
        "decode": (decode_image, (path, config)),
        "whole_image_metrics": (measure, (image, config.analysis_max_side)),
        "detector_inference": (detector, (image,)),
        "assess_default": (assess_image, (path, config)),
        "assess_with_detector": (assess_image, (path, config, detector)),
    }
    timings = {}
    for label, (operation, arguments) in operations.items():
        operation(*arguments)
        timings[label] = latency([timed(operation, *arguments)[1] for _ in range(repeats)])
    return {"dimensions": image.size, "encoded_bytes": path.stat().st_size, **timings}


def positivity_counts(rows):
    detection_groups = {
        "clear_close_up": {"clear_phone_eye", "clear_macro_eye"},
        "full_face": {"full_face"},
        "sharp_non_eye": {"sharp_coffee", "sharp_checkerboard"},
    }
    return {
        group: dict(Counter(
            row["experimental"]["eye_status"] for row in rows if row["name"] in names
        ))
        for group, names in detection_groups.items()
    }


def run_benchmark(args, config):
    source_hashes = verify_sources(args.fixture_dir)
    with TemporaryDirectory(prefix="aurora-quality-fixtures-") as directory:
        fixtures, benchmark_paths = make_fixtures(args.fixture_dir, Path(directory))
        detector = detector_for(args.model)
        import cv2

        rows = []
        for fixture in fixtures:
            result = assess_image(fixture.path, config, detector)
            rows.append({
                "name": fixture.name,
                "provenance": fixture.provenance,
                "reference": fixture.reference,
                "default": asdict(assess_image(fixture.path, config)),
                "experimental": asdict(result),
            })
        cold = {path.name: cold_benchmark(args, path) for path in benchmark_paths}
        warm = {
            path.name: warm_benchmark(path, config, detector, args.repeats)
            for path in benchmark_paths
        }

    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_affinity_size": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
            else os.cpu_count(),
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "dependencies": {
                name: sized_dependency(name)
                for name in ("numpy", "Pillow", "PyYAML", "opencv-python-headless", "opencv-python")
            },
            "model_bytes": args.model.stat().st_size,
            "model_sha256": digest("sha256", args.model.read_bytes()).hexdigest(),
            "config_sha256": digest("sha256", args.config.read_bytes()).hexdigest(),
        },
        "source_sha256": source_hashes,
        "feasibility": {
            "default": outcome_counts(rows, "default"),
            "experimental": outcome_counts(rows, "experimental"),
            "detector_by_group": positivity_counts(rows),
            "rows": rows,
        },
        "cold": cold,
        "warm": warm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, help="Local directory of verified public assets")
    parser.add_argument("--model", required=True, type=Path, help="Verified local eye cascade")
    parser.add_argument("--config", type=Path, default=Path("configs/quality_config.yaml"))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cold-repeats", type=int, default=5)
    parser.add_argument("--cold-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        config = QualityConfig.load(args.config)
        if args.cold_worker:
            result = cold_worker(args.model, args.cold_worker, config)
        else:
            if args.fixture_dir is None or min(args.repeats, args.cold_repeats) < 1:
                parser.error("--fixture-dir and positive repeat counts are required")
            result = run_benchmark(args, config)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
