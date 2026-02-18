#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAR="${1:-/root/gemma-probe-selfcontained.tar}"
IMAGE_NAME="${2:-gemma-probe:selfcontained}"

mkdir -p /root/gemma-probe/out
docker load -i "${IMAGE_TAR}"

docker run --gpus all --rm \
  -v /root/gemma-probe/out:/workspace/out \
  "${IMAGE_NAME}" \
  python train_probe.py --config configs/probe.yaml
