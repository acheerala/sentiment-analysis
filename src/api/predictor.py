"""
Inference engine that wraps model + tokenizer into a clean predict() interface.
Designed for use by both the FastAPI service and standalone scripts.
"""

import numpy as np
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.models.sentiment_model import load_model
from src.data.preprocessing import SequenceProcessor, TextPreprocessor
from configs.config import data_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

LABEL_MAP = {0: "NEGATIVE", 1: "POSITIVE"}


class SentimentPredictor:
    """
    Singleton-friendly inference class.

    Usage:
        predictor = SentimentPredictor()
        result = predictor.predict("This movie was amazing!")
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        logger.info("Initializing SentimentPredictor (singleton)...")
        self.model = load_model()
        self.seq_processor = SequenceProcessor().load()
        self.text_preprocessor = TextPreprocessor()
        self._initialized = True
        logger.info("SentimentPredictor ready.")

    def predict(self, text: str) -> dict:
        """
        Predicts sentiment for a single text.

        Returns:
            {
              "label": "POSITIVE" | "NEGATIVE",
              "confidence": float (0–1),
              "positive_probability": float,
              "negative_probability": float,
            }
        """
        cleaned = self.text_preprocessor.clean(text)
        sequence = self.seq_processor.transform([cleaned])
        proba = float(self.model.predict(sequence, verbose=0)[0][0])
        label = LABEL_MAP[int(proba >= 0.5)]
        confidence = proba if proba >= 0.5 else 1 - proba

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "positive_probability": round(proba, 4),
            "negative_probability": round(1 - proba, 4),
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Runs batch inference efficiently."""
        cleaned = self.text_preprocessor.clean_batch(texts)
        sequences = self.seq_processor.transform(cleaned)
        probas = self.model.predict(sequences, verbose=0).flatten()
        results = []
        for proba in probas:
            label = LABEL_MAP[int(proba >= 0.5)]
            confidence = float(proba if proba >= 0.5 else 1 - proba)
            results.append({
                "label": label,
                "confidence": round(confidence, 4),
                "positive_probability": round(float(proba), 4),
                "negative_probability": round(float(1 - proba), 4),
            })
        return results
