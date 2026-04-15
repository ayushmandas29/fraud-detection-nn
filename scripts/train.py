"""
Training Script
Entry point for training the fraud detection model.
Usage: python scripts/train.py [--synthetic] [--data-path PATH]
"""

import os
import sys
import argparse
import logging

import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.trainer import Trainer


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for training."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/training.log", mode="a"),
        ],
    )


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Train the Fraud Detection Neural Network"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to training data CSV file",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data for training (demo/testing)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving model artifacts",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    args = parser.parse_args()

    # Setup
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("🛡️  FRAUD DETECTION MODEL TRAINING")
    logger.info("=" * 60)

    # Load config
    config = load_config(args.config)
    logger.info(f"Configuration loaded from {args.config}")

    # Create trainer and run
    trainer = Trainer(config)
    metadata = trainer.run(
        data_path=args.data_path,
        use_synthetic=args.synthetic,
        save=not args.no_save,
    )

    # Final summary
    results = metadata.get("training_results", {})
    logger.info("\n" + "=" * 60)
    logger.info("📊 TRAINING SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Best Val AUC:   {results.get('best_val_auc', 'N/A')}")
    logger.info(f"  Best Epoch:     {results.get('best_epoch', 'N/A')}")
    logger.info(f"  Training Time:  {results.get('training_time_seconds', 'N/A')}s")
    logger.info(f"  Total Pipeline: {metadata.get('total_pipeline_time', 'N/A')}s")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
