"""Run provisional local image quality checks."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from aurora.quality import OpenCVEyeDetector, QualityConfig, assess_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--config")
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--experimental-eye-model", metavar="XML",
        help="Run opt-in eye localization using a verified local OpenCV cascade.",
    )
    models.add_argument(
        "--experimental-learned-eye-model", metavar="CHECKPOINT",
        help="Run opt-in eye localization using a pinned research checkpoint.",
    )
    parser.add_argument("--model-sha256", help="Trusted SHA-256 for the learned checkpoint")
    parser.add_argument("--research-approval", type=Path, help="Trusted local research approval record")
    args = parser.parse_args()
    if args.research_approval and not args.experimental_learned_eye_model:
        parser.error("--research-approval requires --experimental-learned-eye-model")
    if bool(args.experimental_learned_eye_model) != bool(args.model_sha256):
        parser.error("--experimental-learned-eye-model and --model-sha256 must be used together")
    try:
        config = QualityConfig.load(args.config) if args.config else QualityConfig()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    detector = None
    if args.experimental_eye_model:
        detector = OpenCVEyeDetector(args.experimental_eye_model)
    elif args.experimental_learned_eye_model:
        try:
            from aurora.quality.artifacts import ResearchApproval
            from aurora.quality.detector.inference import LearnedEyeDetector
        except (ImportError, OSError):
            pass  # The base quality CLI works independently of the optional detector runtime.
        else:
            approval = None
            if args.research_approval:
                try:
                    approval = ResearchApproval(**json.loads(args.research_approval.read_text()))
                except (OSError, TypeError, ValueError) as exc:
                    parser.error(f"Invalid local research approval: {exc}")
            detector = LearnedEyeDetector(
                args.experimental_learned_eye_model, expected_sha256=args.model_sha256,
                approval=approval,
            )
    result = assess_image(args.image, config, detector)
    print(json.dumps(asdict(result), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
