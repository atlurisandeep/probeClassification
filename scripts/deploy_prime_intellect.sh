#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/deploy_prime_intellect.sh <HOST> <PORT> [USER] [IMAGE_TAR]
# Example:
#   ./scripts/deploy_prime_intellect.sh 209.20.159.50 1234 root gemma-probe-selfcontained.tar

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <HOST> <PORT> [USER] [IMAGE_TAR]"
  exit 1
fi

HOST="$1"
PORT="$2"
USER="${3:-root}"
IMAGE_TAR="${4:-gemma-probe-selfcontained.tar}"

if [[ ! -f "${IMAGE_TAR}" ]]; then
  echo "Missing ${IMAGE_TAR}. Build it first with scripts/build_self_contained_image.sh"
  exit 1
fi

scp -P "${PORT}" "${IMAGE_TAR}" "${USER}@${HOST}:/root/"
scp -P "${PORT}" -r scripts "${USER}@${HOST}:/root/gemma-probe/"

echo "Copied ${IMAGE_TAR} and scripts/ to ${USER}@${HOST}:${PORT}"
