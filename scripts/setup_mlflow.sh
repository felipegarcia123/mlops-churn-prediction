#!/bin/bash
# Start MLflow tracking server with local file backend

set -e

BACKEND_STORE="sqlite:///mlflow.db"
ARTIFACT_ROOT="./mlartifacts"
HOST="0.0.0.0"
PORT=5000

echo "Starting MLflow server..."
echo "  Backend store: $BACKEND_STORE"
echo "  Artifact root: $ARTIFACT_ROOT"
echo "  URL: http://$HOST:$PORT"

mlflow server \
    --backend-store-uri "$BACKEND_STORE" \
    --default-artifact-root "$ARTIFACT_ROOT" \
    --host "$HOST" \
    --port "$PORT"
