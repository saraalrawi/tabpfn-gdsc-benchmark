#!/usr/bin/env python3
"""Script to download GDSC2 data files from cancerrxgene.org."""

import logging
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Direct download URLs for GDSC2 data
# These URLs are from the GDSC bulk download page
DOWNLOAD_URLS = {
    "drug_response": {
        "url": "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC2_fitted_dose_response_27Oct23.xlsx",
        "filename": "GDSC2_fitted_dose_response_27Oct23.xlsx",
        "description": "GDSC2 drug response data (IC50 values)",
    },
    "cell_lines": {
        "url": "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/Cell_Lines_Details.xlsx",
        "filename": "Cell_Lines_Details.xlsx",
        "description": "Cell line annotations",
    },
    "compounds": {
        "url": "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/screened_compounds_rel_8.5.csv",
        "filename": "screened_compounds_rel_8.5.csv",
        "description": "Screened compounds information",
    },
}


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


def get_data_dir() -> Path:
    """Get the raw data directory."""
    return get_project_root() / "data" / "raw"


def download_file(url: str, dest_path: Path, description: str) -> bool:
    """Download a file with progress bar.

    Args:
        url: URL to download from.
        dest_path: Destination path for the file.
        description: Description for the progress bar.

    Returns:
        True if download successful, False otherwise.
    """
    try:
        logger.info(f"Downloading: {description}")
        logger.info(f"URL: {url}")

        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))

        with open(dest_path, "wb") as f:
            with tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=dest_path.name,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        logger.info(f"✓ Saved to: {dest_path}")
        return True

    except requests.exceptions.RequestException as e:
        logger.error(f"✗ Failed to download {url}: {e}")
        return False


def convert_xlsx_to_csv(xlsx_path: Path) -> Path:
    """Convert an Excel file to CSV format.

    Args:
        xlsx_path: Path to the Excel file.

    Returns:
        Path to the created CSV file.
    """
    import pandas as pd

    csv_path = xlsx_path.with_suffix(".csv")
    logger.info(f"Converting {xlsx_path.name} to CSV...")

    df = pd.read_excel(xlsx_path)
    df.to_csv(csv_path, index=False)

    logger.info(f"✓ Created: {csv_path.name}")
    return csv_path


def create_data_directories() -> Path:
    """Create the data directory structure if it doesn't exist.

    Returns:
        Path to the raw data directory.
    """
    data_dir = get_data_dir()
    processed_dir = get_project_root() / "data" / "processed"
    results_dir = get_project_root() / "results"

    for directory in [data_dir, processed_dir, results_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    return data_dir


def main() -> int:
    """Main function to download GDSC2 data files.

    Returns:
        Exit code (0 if successful, 1 otherwise).
    """
    print("\n" + "=" * 60)
    print("GDSC2 Data Downloader")
    print("=" * 60)

    # Create directories
    data_dir = create_data_directories()
    print(f"\nDownload directory: {data_dir.absolute()}\n")

    success_count = 0
    total_files = len(DOWNLOAD_URLS)

    for key, info in DOWNLOAD_URLS.items():
        dest_path = data_dir / info["filename"]

        # Check if file already exists
        if dest_path.exists():
            logger.info(f"✓ Already exists: {info['filename']}")
            success_count += 1
            continue

        # Download the file
        if download_file(info["url"], dest_path, info["description"]):
            success_count += 1

            # Convert Excel files to CSV for easier processing
            if dest_path.suffix == ".xlsx":
                try:
                    convert_xlsx_to_csv(dest_path)
                except Exception as e:
                    logger.warning(f"Could not convert to CSV: {e}")

    print("\n" + "-" * 60)
    print(f"Download complete: {success_count}/{total_files} files")

    if success_count == total_files:
        print("\n✓ All files downloaded successfully!")
        print("\nYou can now run the benchmark with:")
        print("  python scripts/run_benchmark.py")
        return 0
    else:
        print("\n✗ Some files failed to download.")
        print("Please check the error messages above and try again.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
