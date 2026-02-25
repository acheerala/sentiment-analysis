"""
Training pipeline with:
  - Keras callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
  - MLflow experiment tracking (metrics, params, artifacts)
  - Post-training evaluation & reporting
"""

import time
import numpy as np
import mlflow
import mlflow.keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau,
    ModelCheckpoint, TensorBoard
)

from configs.config import (
    training_config, mlflow_config, TrainingConfig,
    MLflowConfig, MODEL_DIR, LOG_DIR
)
from src.utils.logger import get_logger

logger = get_logger(__name__, "training.log")


# ─── Callbacks ────────────────────────────────────────────────────────────────
def build_callbacks(cfg: TrainingConfig = training_config) -> list:
    checkpoint_path = str(MODEL_DIR / "best_model.keras")
    callbacks = [
        EarlyStopping(
            monitor="val_auc",
            patience=cfg.early_stopping_patience,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg.reduce_lr_factor,
            patience=cfg.reduce_lr_patience,
            min_lr=cfg.min_lr,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        TensorBoard(
            log_dir=str(LOG_DIR / "tensorboard"),
            histogram_freq=1,
        ),
    ]
    logger.info("Callbacks configured.")
    return callbacks


# ─── Training ─────────────────────────────────────────────────────────────────
def train(
    model: tf.keras.Model,
    datasets: dict,
    train_cfg: TrainingConfig = training_config,
    mf_cfg: MLflowConfig = mlflow_config,
) -> tuple[tf.keras.Model, dict]:
    """
    Trains the model and logs everything to MLflow.

    Args:
        model:     Compiled Keras model.
        datasets:  Output from build_datasets().
        train_cfg: Training hyperparameters.
        mf_cfg:    MLflow configuration.

    Returns:
        Tuple of (trained model, history dict).
    """
    mlflow.set_tracking_uri(mf_cfg.tracking_uri)
    mlflow.set_experiment(mf_cfg.experiment_name)

    with mlflow.start_run(run_name=mf_cfg.run_name, tags=mf_cfg.tags) as run:
        logger.info(f"MLflow run started: {run.info.run_id}")

        # ── Log hyperparameters ──────────────────────────────────────────────
        mlflow.log_params({
            "epochs": train_cfg.epochs,
            "batch_size": train_cfg.batch_size,
            "learning_rate": train_cfg.learning_rate,
            "early_stopping_patience": train_cfg.early_stopping_patience,
            "optimizer": "Adam",
            "loss": "binary_crossentropy",
        })

        # ── MLflow autolog (captures per-epoch metrics automatically) ────────
        mlflow.keras.autolog(log_models=True,log_every_epoch=True)

        # ── Train ────────────────────────────────────────────────────────────
        start = time.time()
        history = model.fit(
            datasets["X_train"], datasets["y_train"],
            validation_data=(datasets["X_val"], datasets["y_val"]),
            epochs=train_cfg.epochs,
            batch_size=train_cfg.batch_size,
            callbacks=build_callbacks(train_cfg),
            verbose=1,
        )
        elapsed = time.time() - start
        mlflow.log_metric("training_time_seconds", round(elapsed, 2))
        logger.info(f"Training completed in {elapsed:.1f}s")

        # ── Evaluate on test set ─────────────────────────────────────────────
        eval_metrics = evaluate(model, datasets, run_id=run.info.run_id)
        mlflow.log_metrics(eval_metrics)

        # ── Log artifacts ────────────────────────────────────────────────────
        _log_training_plots(history, run.info.run_id)
        _log_confusion_matrix(model, datasets, run.info.run_id)
        _log_roc_curve(model, datasets, run.info.run_id)

        # ── Save & log model ─────────────────────────────────────────────────
        from src.models.sentiment_model import save_model
        model_path = save_model(model)
        mlflow.log_artifact(model_path, artifact_path="model")
        mlflow.log_artifact(str(Path(__file__).parent.parent.parent / "configs" / "config.py"))

        logger.info(f"MLflow run {run.info.run_id} complete.")

    return model, history.history


# ─── Evaluation ───────────────────────────────────────────────────────────────
def evaluate(model: tf.keras.Model, datasets: dict, run_id: str = "") -> dict:
    """Computes test-set metrics and prints a classification report."""
    logger.info("Evaluating on test set...")
    y_pred_proba = model.predict(datasets["X_test"], verbose=0).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)
    y_true = datasets["y_test"]

    report = classification_report(y_true, y_pred, target_names=["Negative", "Positive"])
    auc = roc_auc_score(y_true, y_pred_proba)

    logger.info(f"\n{report}")
    logger.info(f"ROC-AUC: {auc:.4f}")

    metrics = {
        "test_roc_auc": round(auc, 4),
        "test_accuracy": round(float(np.mean(y_pred == y_true)), 4),
    }
    return metrics


# ─── Plot Helpers ─────────────────────────────────────────────────────────────
def _log_training_plots(history, run_id: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14)

    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="Train Acc")
    axes[1].plot(history.history["val_accuracy"], label="Val Acc")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    path = str(LOG_DIR / f"training_history_{run_id[:8]}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    mlflow.log_artifact(path, artifact_path="plots")
    logger.info(f"Training plot saved → {path}")


def _log_confusion_matrix(model: tf.keras.Model, datasets: dict, run_id: str) -> None:
    y_pred = (model.predict(datasets["X_test"], verbose=0).flatten() >= 0.5).astype(int)
    cm = confusion_matrix(datasets["y_test"], y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    path = str(LOG_DIR / f"confusion_matrix_{run_id[:8]}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    mlflow.log_artifact(path, artifact_path="plots")


def _log_roc_curve(model: tf.keras.Model, datasets: dict, run_id: str) -> None:
    y_proba = model.predict(datasets["X_test"], verbose=0).flatten()
    fpr, tpr, _ = roc_curve(datasets["y_test"], y_proba)
    auc = roc_auc_score(datasets["y_test"], y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}", color="royalblue")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    path = str(LOG_DIR / f"roc_curve_{run_id[:8]}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    mlflow.log_artifact(path, artifact_path="plots")