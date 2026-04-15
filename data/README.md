# Data Directory

This directory stores the credit card fraud detection dataset.

## Download Data

Run the download script to get the dataset:

```bash
python scripts/download_data.py
```

This will either:
1. Download the real dataset from Kaggle (requires Kaggle API key)
2. Generate a synthetic dataset with similar statistical properties

## Dataset Information

- **Source**: [Credit Card Fraud Detection - Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Samples**: 284,807 transactions
- **Fraud Rate**: 0.173% (492 fraudulent transactions)
- **Features**: 30 (V1-V28 PCA-transformed + Time + Amount)
- **Target**: `Class` (0 = legitimate, 1 = fraud)

## Files

| File | Description |
|------|-------------|
| `creditcard.csv` | Raw dataset (not committed to git) |
| `processed/` | Preprocessed data artifacts |

> **Note**: Data files are excluded from git via `.gitignore`.
