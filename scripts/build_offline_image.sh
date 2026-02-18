#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${1:-gemma-probe:offline}"
TAR_PATH="${2:-gemma-probe-offline.tar}"

docker build -t "${IMAGE_NAME}" .
docker save "${IMAGE_NAME}" -o "${TAR_PATH}"

echo "Saved image tar: ${TAR_PATH}"

