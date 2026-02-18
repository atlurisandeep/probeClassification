#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAR="${1:-/root/gemma-probe-offline.tar}"
IMAGE_NAME="${2:-gemma-probe:offline}"

mkdir -p /root/gemma-probe/out
docker load -i "${IMAGE_TAR}"

docker run --gpus all --rm \
  -v /root/gemma-probe/data:/workspace/data \
  -v /root/gemma-probe/models:/workspace/models \
  -v /root/gemma-probe/out:/workspace/out \
  "${IMAGE_NAME}" \
  python train_probe.py --config configs/probe.yaml
