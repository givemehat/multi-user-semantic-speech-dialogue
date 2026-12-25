#!/usr/bin/env bash
# Launch full-scale JSC comparison (LSTM vs GRU vs TCN vs Transformer vs MLP)
# on an NVIDIA GPU host using the official NVIDIA NGC PyTorch container.
set -euo pipefail

if [[ -z "${NGC_API_KEY:-}" ]]; then
  echo "ERROR: NGC_API_KEY is not set. Export your NGC API key before running."
  exit 1
fi

IMAGE="nvcr.io/nvidia/pytorch:24.12-py3"
echo "Logging in to nvcr.io..."
echo "$NGC_API_KEY" | docker login nvcr.io -u '$oauthtoken' --password-stdin

echo "Pulling $IMAGE..."
docker pull "$IMAGE"

echo "Running full paper-scale JSC benchmark on NVIDIA GPU..."
docker run --gpus all --rm \
  -v "$(pwd):/workspace" \
  -w /workspace \
  "$IMAGE" \
  bash -c "pip install --no-cache-dir -q pyyaml matplotlib scipy tqdm && python -m scripts.compare_jsc_codecs --paper-scale --epochs 40 --train-batches 64 --eval-batches 20 --seq-len 128 --device cuda"
