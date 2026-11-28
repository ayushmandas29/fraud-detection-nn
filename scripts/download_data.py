"""
Dataset Download Script
Downloads the Credit Card Fraud Detection dataset from Kaggle
or generates synthetic data if Kaggle API is not configured.
"""

import argparse
import os
import sys
import logging

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)


def download_from_kaggle() -> bool:
    """
    Attempt to download dataset from Kaggle using Kaggle API.
    Returns True if successfully downloaded, False otherwise.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()

        os.makedirs("data", exist_ok=True)
        api.dataset_download_files(
            "mlg-ulb/creditcardfraud",
            path="data/",
            unzip=True,
        )
        if os.path.exists("data/creditcard.csv"):
            logger.info("✅ Dataset downloaded from Kaggle successfully!")
            return True
        else:
            logger.error("Kaggle archive downloaded but creditcard.csv not found.")
            return False
    except Exception as e:
        logger.error(f"Kaggle download failed: {e}")
        return False


def generate_synthetic_dataset():
    """Generate a synthetic dataset that mimics real fraud data for development/testing."""
    logger.info("Generating synthetic credit card fraud dataset for testing...")

    n_samples = 284807
    n_features = 28
    fraud_ratio = 0.00173

    X, y = DataLoader.generate_synthetic_data(
        n_samples=n_samples,
        n_features=n_features,
        fraud_ratio=fraud_ratio,
        random_state=42,
    )

    columns = [f"V{i}" for i in range(1, n_features + 1)]
    df = pd.DataFrame(X, columns=columns)

    df.insert(0, "Time", np.sort(np.random.uniform(0, 172800, n_samples)))
    df["Amount"] = np.abs(np.random.lognormal(mean=4.0, sigma=2.0, size=n_samples))
    df["Class"] = y.astype(int)

    os.makedirs("data", exist_ok=True)
    output_path = "data/creditcard.csv"
    df.to_csv(output_path, index=False)

    fraud_count = int(y.sum())
    logger.info(f"✅ Synthetic dataset saved to {output_path}")
    logger.info(f"   Total samples: {n_samples:,}")
    logger.info(f"   Fraud samples: {fraud_count:,} ({fraud_count/n_samples*100:.3f}%)")
    logger.info(f"   Features: {df.shape[1]} columns")


def main():
    parser = argparse.ArgumentParser(description="Download credit card fraud dataset.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Explicitly generate synthetic dataset for offline dev/tests.",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("📥 FRAUD DETECTION - DATASET INGESTION")
    logger.info("=" * 60)

    if args.synthetic:
        logger.warning("Generating synthetic data because --synthetic flag was explicitly passed.")
        generate_synthetic_dataset()
        return

    csv_path = os.path.join("data", "creditcard.csv")
    if os.path.exists(csv_path):
        logger.info(f"✅ Real dataset already exists at {csv_path} ({os.path.getsize(csv_path) / (1024*1024):.1f} MB)")
        return

    logger.info("Attempting download from Kaggle (mlg-ulb/creditcardfraud)...")
    success = download_from_kaggle()

    if not success or not os.path.exists(csv_path):
        logger.error(
            "\n❌ Real creditcard.csv dataset could not be downloaded automatically.\n"
            "To use real data:\n"
            "  1. Download 'creditcard.csv' directly from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "  2. Place it into the 'data/' directory: data/creditcard.csv\n"
            "  OR\n"
            "  3. Configure your Kaggle API key at ~/.kaggle/kaggle.json or set KAGGLE_USERNAME and KAGGLE_KEY env vars.\n\n"
            "If you explicitly want synthetic data for offline testing only, run:\n"
            "  python scripts/download_data.py --synthetic\n"
        )
        sys.exit(1)

    logger.info("\n✅ Real data ready! You can now run training:\n   python scripts/train.py")


if __name__ == "__main__":
    main()
