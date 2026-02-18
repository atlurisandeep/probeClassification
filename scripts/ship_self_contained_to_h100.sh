#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <H100_IP> <SSH_KEY_PATH> [IMAGE_TAR_PATH]"
  exit 1
fi

H100_IP="$1"
SSH_KEY="$2"
IMAGE_TAR="${3:-gemma-probe-selfcontained.tar}"

scp -i "${SSH_KEY}" "${IMAGE_TAR}" "root@${H100_IP}:/root/"
scp -i "${SSH_KEY}" -r scripts "root@${H100_IP}:/root/gemma-probe/"

echo "Copied ${IMAGE_TAR} and scripts/ to root@${H100_IP}"
