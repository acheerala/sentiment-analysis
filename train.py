"""
Main entrypoint for training the sentiment analysis model.

Usage:
    python train.py
    python train.py --epochs 20 --batch-size 32 --lr 0.0005
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs.config import training_config, model_config
from src.data.preprocessing import build_datasets
from src.models.sentiment_model import build_sentiment_model, compile_model
from src.training.trainer import train
from src.utils.logger import get_logger

logger = get_logger(__name__, "main_train.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Sentiment Analysis Model")
    parser.add_argument("--epochs",     type=int,   default=training_config.epochs)
    parser.add_argument("--batch-size", type=int,   default=training_config.batch_size)
    parser.add_argument("--lr",         type=float, default=training_config.learning_rate)
    return parser.parse_args()


def main():
    args = parse_args()

    # Override config with CLI args
    training_config.epochs = args.epochs
    training_config.batch_size = args.batch_size
    training_config.learning_rate = args.lr

    logger.info("=" * 60)
    logger.info("  Sentiment Analysis — Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"  Epochs:     {training_config.epochs}")
    logger.info(f"  Batch size: {training_config.batch_size}")
    logger.info(f"  LR:         {training_config.learning_rate}")
    logger.info("=" * 60)

    # 1. Build datasets
    datasets = build_datasets()

    # 2. Build & compile model
    model = build_sentiment_model(vocab_size=datasets["vocab_size"])
    model = compile_model(model, learning_rate=training_config.learning_rate)

    # 3. Train with MLflow tracking
    model, history = train(model, datasets)

    logger.info("Training pipeline complete. Model ready for deployment.")
    logger.info("Run `python serve.py` to start the API server.")


if __name__ == "__main__":
    main()
