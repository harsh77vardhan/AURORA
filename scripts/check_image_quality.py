"""Run provisional local image quality checks."""
import argparse
import json
from dataclasses import asdict
from aurora.quality import OpenCVEyeDetector, QualityConfig, assess_image

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--config")
    parser.add_argument(
        "--experimental-eye-model", metavar="XML",
        help="Run opt-in eye localization using a verified local OpenCV cascade.",
    )
    args = parser.parse_args()
    try:
        config = QualityConfig.load(args.config) if args.config else QualityConfig()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    detector = OpenCVEyeDetector(args.experimental_eye_model) if args.experimental_eye_model else None
    result = assess_image(args.image, config, detector)
    print(json.dumps(asdict(result), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
