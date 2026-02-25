"""
Starts the FastAPI sentiment analysis server.

Usage:
    python serve.py
    python serve.py --host 0.0.0.0 --port 8080
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn
from configs.config import api_config


def parse_args():
    parser = argparse.ArgumentParser(description="Start Sentiment Analysis API")
    parser.add_argument("--host",   default=api_config.host)
    parser.add_argument("--port",   type=int, default=api_config.port)
    parser.add_argument("--reload", action="store_true", help="Enable hot reload (dev only)")
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"\n🚀 Starting {api_config.title} on http://{args.host}:{args.port}")
    print(f"📖 Swagger UI  → http://localhost:{args.port}/docs")
    print(f"📊 ReDoc       → http://localhost:{args.port}/redoc\n")

    uvicorn.run(
        "src.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        log_level="info",
    )
