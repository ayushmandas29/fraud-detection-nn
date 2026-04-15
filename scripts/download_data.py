"""
Dataset Download Script
Downloads the Credit Card Fraud Detection dataset from Kaggle
or generates synthetic data if Kaggle API is not configured.
"""

import os
import sys
import logging

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)


def download_from_kaggle():
    """Attempt to download dataset from Kaggle."""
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
        logger.info("✅ Dataset downloaded from Kaggle successfully!")
        return True
    except Exception as e:
        logger.warning(f"Kaggle download failed: {e}")
        return False


def generate_synthetic_dataset():
    """Generate a synthetic dataset that mimics real fraud data."""
    logger.info("Generating synthetic credit card fraud dataset...")
    
    n_samples = 284807  # Same size as real dataset
    n_features = 28
    fraud_ratio = 0.00173  # Same as real dataset
    
    X, y = DataLoader.generate_synthetic_data(
        n_samples=n_samples,
        n_features=n_features,
        fraud_ratio=fraud_ratio,
        random_state=42,
    )
    
    # Create DataFrame matching real dataset format
    columns = [f"V{i}" for i in range(1, n_features + 1)]
    df = pd.DataFrame(X, columns=columns)
    
    # Add Time and Amount columns
    df.insert(0, "Time", np.sort(np.random.uniform(0, 172800, n_samples)))
    df["Amount"] = np.abs(np.random.lognormal(mean=4.0, sigma=2.0, size=n_samples))
    df["Class"] = y.astype(int)
    
    # Save
    os.makedirs("data", exist_ok=True)
    output_path = "data/creditcard.csv"
    df.to_csv(output_path, index=False)
    
    fraud_count = int(y.sum())
    logger.info(f"✅ Synthetic dataset saved to {output_path}")
    logger.info(f"   Total samples: {n_samples:,}")
    logger.info(f"   Fraud samples: {fraud_count:,} ({fraud_count/n_samples*100:.3f}%)")
    logger.info(f"   Features: {df.shape[1]} columns")
    logger.info(f"   File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")


def main():
    logger.info("=" * 50)
    logger.info("📥 FRAUD DETECTION - DATA DOWNLOAD")
    logger.info("=" * 50)
    
    # Try Kaggle first, fall back to synthetic
    if not download_from_kaggle():
        logger.info("\nFalling back to synthetic data generation...")
        logger.info("(Set up Kaggle API for real data: https://github.com/Kaggle/kaggle-api)")
        generate_synthetic_dataset()
    
    logger.info("\n✅ Data ready! You can now run training:")
    logger.info("   python scripts/train.py")


if __name__ == "__main__":
    main()
