"""
Central configuration for the Sentiment Analysis project.
All hyperparameters, paths, and settings are defined here.
"""

from dataclasses import dataclass, field
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models" / "saved"
TOKENIZER_DIR = ROOT_DIR / "models" / "tokenizer"
LOG_DIR = ROOT_DIR / "logs"
MLFLOW_DIR = ROOT_DIR / "mlruns"

for _dir in [DATA_DIR, MODEL_DIR, TOKENIZER_DIR, LOG_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ─── Data Config ──────────────────────────────────────────────────────────────
@dataclass
class DataConfig:
    max_vocab_size: int = 20_000
    max_sequence_length: int = 200
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    oov_token: str = "<OOV>"


# ─── Model Config ─────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    embedding_dim: int = 128
    lstm_units: int = 64
    dense_units: int = 32
    dropout_rate: float = 0.4
    recurrent_dropout: float = 0.2
    num_classes: int = 2
    model_name: str = "sentiment_lstm"


# ─── Training Config ──────────────────────────────────────────────────────────
@dataclass
class TrainingConfig:
    epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 1e-3
    early_stopping_patience: int = 3
    reduce_lr_patience: int = 2
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6


# ─── API Config ───────────────────────────────────────────────────────────────
@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    title: str = "Sentiment Analysis API"
    version: str = "1.0.0"
    description: str = "LSTM-based sentiment analysis powered by TensorFlow & NLTK"


# ─── MLflow Config ────────────────────────────────────────────────────────────
@dataclass
class MLflowConfig:
    experiment_name: str = "sentiment-analysis"
    tracking_uri: str = "http://localhost:5000" #str(MLFLOW_DIR)
    run_name: str = "lstm-run"
    tags: dict = field(default_factory=lambda: {
        "model_type": "LSTM",
        "framework": "TensorFlow",
        "task": "binary-classification"
    })


# ─── Singleton instances ───────────────────────────────────────────────────────
data_config = DataConfig()
model_config = ModelConfig()
training_config = TrainingConfig()
api_config = APIConfig()
mlflow_config = MLflowConfig()
