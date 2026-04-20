#!/bin/bash
echo "Starting Backend Server..."
PORT=${PORT:-5500}
python -m uvicorn app:app --reload --host 0.0.0.0 --port "$PORT"
