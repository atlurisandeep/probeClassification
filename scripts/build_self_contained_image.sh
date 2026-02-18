#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${1:-gemma-probe:selfcontained}"
TAR_PATH="${2:-gemma-probe-selfcontained.tar}"

if [[ ! -d "models/gemma" ]]; then
  echo "Missing models/gemma. Put Gemma files under models/gemma before building."
  exit 1
fi

if [[ ! -f "data/train.jsonl" || ! -f "data/val.jsonl" ]]; then
  echo "Missing data/train.jsonl or data/val.jsonl."
  exit 1
fi

docker build -f Dockerfile.selfcontained -t "${IMAGE_NAME}" .
docker save "${IMAGE_NAME}" -o "${TAR_PATH}"

echo "Saved self-contained image tar: ${TAR_PATH}"

