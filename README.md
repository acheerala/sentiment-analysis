# 🎭 Sentiment Analysis — Production-Grade NLP Pipeline

A professional sentiment analysis system built with **TensorFlow**, **NLTK**, **MLflow**, and **FastAPI**.

## 📁 Project Structure

```
sentiment_analysis/
├── configs/
│   └── config.py              # All hyperparameters & paths (single source of truth)
├── src/
│   ├── data/
│   │   └── preprocessing.py   # NLTK text cleaning, tokenization, dataset splits
│   ├── models/
│   │   └── sentiment_model.py # Bidirectional LSTM architecture
│   ├── training/
│   │   └── trainer.py         # Training loop + MLflow observability
│   ├── api/
│   │   ├── app.py             # FastAPI endpoints
│   │   └── predictor.py       # Inference engine (singleton)
│   └── utils/
│       └── logger.py          # Centralized logging
├── tests/
│   └── test_components.py     # Pytest unit tests
├── train.py                   # Training entrypoint
├── serve.py                   # API server entrypoint
├── Dockerfile                 # Multi-stage Docker build
├── docker-compose.yml         # API + MLflow UI stack
└── requirements.txt
```

## 🧠 Model Architecture

```
Input (sequence) → Embedding(128) → BiLSTM(64) → GlobalMaxPool → BatchNorm → Dense(32) → Sigmoid
```

- **Bidirectional LSTM** captures context from both directions
- **GlobalMaxPooling** extracts the most informative features
- **BatchNormalization** stabilizes training
- **Dropout** (0.4) + **L2 regularization** prevent overfitting

## 🚀 Quick Start

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
# With custom hyperparameters:
python train.py --epochs 20 --batch-size 32 --lr 0.0005
```

### 3. View MLflow dashboard
```bash
mlflow ui --backend-store-uri mlruns/
# Open http://localhost:5000
```

### 4. Start the API server
```bash
python serve.py
# Open http://localhost:8000/docs for Swagger UI
```

## 🐳 Docker Deployment

```bash
# Build & start everything (API + MLflow UI)
docker-compose up --build

# API:     http://localhost:8000/docs
# MLflow:  http://localhost:5000
```

## 📡 API Endpoints

| Method | Endpoint          | Description               |
|--------|-------------------|---------------------------|
| GET    | `/`               | Root / welcome            |
| GET    | `/health`         | Health check + uptime     |
| POST   | `/predict`        | Single text prediction    |
| POST   | `/predict/batch`  | Batch predictions (≤32)   |
| GET    | `/model/info`     | Model metadata            |

### Example Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely fantastic!"}'
```

### Example Response
```json
{
  "text": "This movie was absolutely fantastic!",
  "result": {
    "label": "POSITIVE",
    "confidence": 0.9732,
    "positive_probability": 0.9732,
    "negative_probability": 0.0268
  },
  "processing_time_ms": 12.4
}
```

## 🧪 Running Tests
```bash
pytest tests/ -v
```

## 📊 MLflow Tracking

Every training run automatically logs:
- **Parameters**: epochs, batch size, learning rate, optimizer
- **Metrics**: loss, accuracy, AUC, precision, recall (per epoch)
- **Artifacts**: confusion matrix, ROC curve, training history plots, model files

## ⚙️ Configuration

All settings live in `configs/config.py`. Key knobs:

| Config        | Key Setting            | Default |
|---------------|------------------------|---------|
| Data          | `max_vocab_size`       | 20,000  |
| Data          | `max_sequence_length`  | 200     |
| Model         | `embedding_dim`        | 128     |
| Model         | `lstm_units`           | 64      |
| Training      | `epochs`               | 10      |
| Training      | `learning_rate`        | 1e-3    |
