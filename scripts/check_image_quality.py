"""Run provisional local image quality checks."""
import argparse
import json
from dataclasses import asdict
from aurora.quality import QualityConfig, assess_image

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--config")
    args = parser.parse_args()
    try:
        config = QualityConfig.load(args.config) if args.config else QualityConfig()
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(assess_image(args.image, config)), indent=2))

if __name__ == "__main__":
    main()
