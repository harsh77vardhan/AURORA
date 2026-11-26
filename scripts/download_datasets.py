"""Download the ODIR-5K dataset from Kaggle into ``data/raw/``.

This script uses the official Kaggle API to fetch and extract the
Ocular Disease Intelligent Recognition (ODIR-5K) dataset into the raw data
directory. It contains no preprocessing or model training logic.

Prerequisites:
    - ``kaggle`` and ``pyyaml`` packages installed.
    - Kaggle API credentials configured via ``~/.kaggle/kaggle.json`` or the
      ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` environment variables.

Usage:
    python scripts/download_datasets.py
    python scripts/download_datasets.py --config configs/dataset_config.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml
from dotenv import load_dotenv
from kaggle.api.kaggle_api_extended import KaggleApi

DEFAULT_CONFIG_PATH = Path("configs/dataset_config.yaml")
DEFAULT_KAGGLE_DATASET = "andrewmvd/ocular-disease-recognition-odir5k"
DEFAULT_OUTPUT_DIR = Path("data/raw/odir-5k")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_dataset_config(config_path: Path) -> tuple[str, Path]:
    """Load the Kaggle dataset slug and raw output directory from YAML config.

    Args:
        config_path: Relative path to the dataset YAML configuration file.

    Returns:
        A tuple of ``(kaggle_dataset_slug, output_directory)``.
    """
    if not config_path.exists():
        logger.warning(
            "Config file '%s' not found; falling back to default ODIR-5K settings.",
            config_path,
        )
        return DEFAULT_KAGGLE_DATASET, DEFAULT_OUTPUT_DIR

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    datasets_cfg = config.get("datasets", {})
    dataset_cfg = datasets_cfg.get("baseline") or config.get("dataset", {})
    paths_cfg = config.get("paths", {})

    kaggle_dataset = dataset_cfg.get("kaggle_dataset", DEFAULT_KAGGLE_DATASET)
    output_subdir = dataset_cfg.get("output_subdir") or dataset_cfg.get("name", "odir-5k")
    raw_dir = Path(paths_cfg.get("raw_dir", "data/raw"))

    return kaggle_dataset, raw_dir / output_subdir


def download_odir5k(kaggle_dataset: str, output_dir: Path) -> None:
    """Authenticate with the Kaggle API and download the ODIR-5K dataset.

    Args:
        kaggle_dataset: Kaggle dataset identifier (``owner/dataset-slug``).
        output_dir: Destination directory where files will be downloaded and unzipped.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Ensured destination directory exists: %s", output_dir)

    api = KaggleApi()
    api.authenticate()

    logger.info("Downloading '%s' into '%s'...", kaggle_dataset, output_dir)
    api.dataset_download_files(
        kaggle_dataset,
        path=str(output_dir),
        unzip=True,
        quiet=False,
    )
    logger.info("Download complete.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download the ODIR-5K dataset from Kaggle into data/raw/."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Relative path to dataset_config.yaml (default: configs/dataset_config.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for dataset download."""
    load_dotenv()
    args = parse_args()
    kaggle_dataset, output_dir = load_dataset_config(args.config)
    download_odir5k(kaggle_dataset, output_dir)


if __name__ == "__main__":
    main()
