"""Download the primary anterior eye dataset from Kaggle into ``data/raw/``.

This script uses the official Kaggle API to fetch and extract AURORA's primary
anterior-segment eye disease dataset (``orvile/eye-diseases-classification``)
configured under ``datasets.primary`` in ``configs/dataset_config.yaml``.
It contains no preprocessing or model training logic.

Prerequisites:
    - ``kaggle``, ``pyyaml``, and ``python-dotenv`` packages installed.
    - Kaggle API credentials configured via ``~/.kaggle/kaggle.json`` or the
      ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` environment variables.

Usage:
    python scripts/download_anterior_dataset.py
    python scripts/download_anterior_dataset.py --config configs/dataset_config.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml
from dotenv import load_dotenv
from kaggle.api.kaggle_api_extended import KaggleApi

DEFAULT_CONFIG_PATH = Path("configs/dataset_config.yaml")
DEFAULT_KAGGLE_DATASET = "orvile/eye-diseases-classification"
DEFAULT_OUTPUT_DIR = Path("data/raw/eye-diseases-classification")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_dataset_config(config_path: Path) -> tuple[str, Path]:
    """Load the primary Kaggle dataset slug and output directory from YAML config.

    Args:
        config_path: Relative path to the dataset YAML configuration file.

    Returns:
        A tuple of ``(kaggle_dataset_slug, output_directory)``.
    """
    if not config_path.exists():
        logger.warning(
            "Config file '%s' not found; falling back to default anterior dataset settings.",
            config_path,
        )
        return DEFAULT_KAGGLE_DATASET, DEFAULT_OUTPUT_DIR

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    datasets_cfg = config.get("datasets", {})
    primary_cfg = datasets_cfg.get("primary", {})
    paths_cfg = config.get("paths", {})

    kaggle_dataset = primary_cfg.get("kaggle_dataset", DEFAULT_KAGGLE_DATASET)
    output_subdir = primary_cfg.get("output_subdir") or primary_cfg.get(
        "name", "eye-diseases-classification"
    )
    raw_dir = Path(paths_cfg.get("raw_dir", "data/raw"))

    return kaggle_dataset, raw_dir / output_subdir


def download_anterior_dataset(kaggle_dataset: str, output_dir: Path) -> None:
    """Authenticate with the Kaggle API and download the primary anterior dataset.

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
        description="Download the primary anterior eye dataset from Kaggle into data/raw/."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Relative path to dataset_config.yaml (default: configs/dataset_config.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for primary anterior eye dataset download."""
    load_dotenv()
    args = parse_args()
    kaggle_dataset, output_dir = load_dataset_config(args.config)
    download_anterior_dataset(kaggle_dataset, output_dir)


if __name__ == "__main__":
    main()
