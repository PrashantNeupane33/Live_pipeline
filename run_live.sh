#!/usr/bin/env bash
# Launches the live 3-module pipeline: Producer -> Processor -> Visualizer.
#
# usage: ./run_live.sh <data_dir> [res_x res_y res_z vel_thresh]
#
# Fixed ports: Producer listens on 5001, Processor listens on 5002.
# Start order: Producer, then Processor (connects to Producer, then listens
# for Visualizer), then Visualizer (connects to Processor). Each stage
# retries-with-backoff on connect, so this script's own sleeps are just to
# avoid unnecessary retry spam in the logs, not required for correctness.
set -euo pipefail
cd "$(dirname "$0")"

DATA_DIR="${1:?usage: run_live.sh data_dir [res_x res_y res_z vel_thresh]}"
shift || true
RES_ARGS="${*:-0.5 0.5 0.5 0.8}"

PRODUCER_PORT=5001
PROCESSOR_PORT=5002

echo "Building processor..."
g++ -std=c++17 -O2 -Wall -Wextra processor/processor.cpp -o processor/processor

echo "Starting producer..."
python3 producer/producer.py "$DATA_DIR" --port "$PRODUCER_PORT" &
PRODUCER_PID=$!

cleanup() {
    echo "Shutting down..."
    kill "$PRODUCER_PID" 2>/dev/null || true
}
trap cleanup EXIT

sleep 1

echo "Starting processor..."
processor/processor 127.0.0.1 "$PRODUCER_PORT" "$PROCESSOR_PORT" $RES_ARGS &
PROCESSOR_PID=$!
trap 'kill "$PRODUCER_PID" "$PROCESSOR_PID" 2>/dev/null || true' EXIT

sleep 1

echo "Starting visualizer (foreground)..."
python3 visualizer/visualizer_live.py 127.0.0.1 "$PROCESSOR_PORT"
