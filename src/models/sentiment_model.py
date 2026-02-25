"""
LSTM-based sentiment classification model built with TensorFlow/Keras.
Includes model factory, architecture summary, and persistence helpers.
"""

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout,
    Bidirectional, GlobalMaxPooling1D, BatchNormalization
)
from tensorflow.keras.regularizers import l2

from configs.config import model_config, data_config, ModelConfig, DataConfig, MODEL_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__, "model.log")


# ─── Model Factory ────────────────────────────────────────────────────────────
def build_sentiment_model(
    vocab_size: int,
    model_cfg: ModelConfig = model_config,
    data_cfg: DataConfig = data_config,
) -> Model:
    inputs = Input(shape=(data_cfg.max_sequence_length,), name="input_ids")

    x = Embedding(
        input_dim=vocab_size,
        output_dim=model_cfg.embedding_dim,
        input_length=data_cfg.max_sequence_length,
        name="embedding",
    )(inputs)

    x = Bidirectional(
        LSTM(
            model_cfg.lstm_units,
            return_sequences=True,
            recurrent_dropout=model_cfg.recurrent_dropout,
            kernel_regularizer=l2(1e-4),
        ),
        name="bi_lstm",
    )(x)

    x = GlobalMaxPooling1D(name="global_max_pool")(x)
    x = BatchNormalization(name="batch_norm")(x)
    x = Dense(model_cfg.dense_units, activation="relu", name="dense_1")(x)
    x = Dropout(model_cfg.dropout_rate, name="dropout")(x)
    outputs = Dense(1, activation="sigmoid", name="output")(x)

    model = Model(inputs=inputs, outputs=outputs, name=model_cfg.model_name)
    logger.info(f"Model '{model_cfg.model_name}' built.")
    model.summary(print_fn=logger.info)
    return model


def compile_model(model: Model, learning_rate: float) -> Model:
    """Compiles the model with Adam optimizer and binary cross-entropy loss."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    logger.info(f"Model compiled with lr={learning_rate}")
    return model


# ─── Persistence ──────────────────────────────────────────────────────────────
def save_model(model: Model, name: str | None = None) -> str:
    """
    Saves in native Keras format (.keras).
    Keras 3+ requires an explicit .keras or .h5 extension.
    Returns the full path to the saved file.
    """
    keras_path = str(MODEL_DIR / f"{name or model_config.model_name}.keras")
    model.save(keras_path)
    logger.info(f"Model saved → {keras_path}")
    return keras_path


def load_model(name: str | None = None) -> Model:
    """Loads model from .keras file."""
    keras_path = str(MODEL_DIR / f"{name or model_config.model_name}.keras")
    model = tf.keras.models.load_model(keras_path)
    logger.info(f"Model loaded ← {keras_path}")
    return model