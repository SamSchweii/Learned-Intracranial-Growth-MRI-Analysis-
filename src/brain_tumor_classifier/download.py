from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from brain_tumor_classifier.data import resolve_dataset_root
from brain_tumor_classifier.utils import ensure_directory

DEFAULT_DATASET_SLUG = "masoudnickparvar/brain-tumor-mri-dataset"


def download_kaggle_dataset(
    data_dir: str | Path,
    dataset_slug: str = DEFAULT_DATASET_SLUG,
    force: bool = False,
) -> Path:
    data_dir = Path(data_dir)

    if not force:
        try:
            return resolve_dataset_root(data_dir)
        except FileNotFoundError:
            pass

    ensure_directory(data_dir)
    command = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(data_dir),
        "--unzip",
    ]

    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip() or error.stdout.strip() or str(error)
        raise RuntimeError(
            "Kaggle download failed. Install the `kaggle` package and authenticate with either "
            "`~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables. "
            f"Original error: {details}"
        ) from error

    return resolve_dataset_root(data_dir)


def download_zip_dataset(
    data_dir: str | Path,
    zip_url: str,
    force: bool = False,
) -> Path:
    data_dir = Path(data_dir)

    if not force:
        try:
            return resolve_dataset_root(data_dir)
        except FileNotFoundError:
            pass

    ensure_directory(data_dir)
    archive_path = data_dir / "dataset_download.zip"

    try:
        urllib.request.urlretrieve(zip_url, archive_path)
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(data_dir)
    except Exception as error:
        raise RuntimeError(
            "Direct dataset download failed. Provide a public, directly downloadable zip URL "
            f"that extracts to folders containing Training/ and Testing/. Original error: {error}"
        ) from error
    finally:
        if archive_path.exists():
            archive_path.unlink()

    return resolve_dataset_root(data_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the brain tumor MRI dataset from Kaggle.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/brain_tumor_mri"))
    parser.add_argument("--dataset-slug", type=str, default=DEFAULT_DATASET_SLUG)
    parser.add_argument(
        "--zip-url",
        type=str,
        default=None,
        help="Public direct-download URL for a zip file containing Training/ and Testing/ folders.",
    )
    parser.add_argument("--force", action="store_true", help="Download again even if the dataset already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.zip_url:
        dataset_dir = download_zip_dataset(
            data_dir=args.data_dir,
            zip_url=args.zip_url,
            force=args.force,
        )
    else:
        dataset_dir = download_kaggle_dataset(
            data_dir=args.data_dir,
            dataset_slug=args.dataset_slug,
            force=args.force,
        )
    print(f"Dataset ready at {dataset_dir}")
