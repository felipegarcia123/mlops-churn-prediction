"""Download the Telco Customer Churn dataset.

The dataset can be downloaded from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Usage:
    python scripts/download_data.py

If you have the kaggle CLI installed:
    kaggle datasets download -d blastchar/telco-customer-churn -p data/raw/ --unzip
    mv data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv data/raw/telco_churn.csv

Otherwise, download manually from Kaggle and place as data/raw/telco_churn.csv
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_with_kaggle() -> None:
    """Attempt to download using the kaggle CLI."""
    import subprocess

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            "blastchar/telco-customer-churn",
            "-p",
            str(DATA_DIR),
            "--unzip",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"Kaggle download failed: {result.stderr}")
        print("Please download manually from:")
        print("  https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print(f"  Place the CSV as: {DATA_DIR / 'telco_churn.csv'}")
        sys.exit(1)

    # Rename the file
    src = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    dst = DATA_DIR / "telco_churn.csv"
    if src.exists():
        src.rename(dst)
    print(f"Dataset saved to {dst}")


if __name__ == "__main__":
    download_with_kaggle()
