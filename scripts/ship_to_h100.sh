#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <H100_IP> <SSH_KEY_PATH> [IMAGE_TAR_PATH]"
  exit 1
fi

H100_IP="$1"
SSH_KEY="$2"
IMAGE_TAR="${3:-gemma-probe-offline.tar}"

scp -i "${SSH_KEY}" "${IMAGE_TAR}" "root@${H100_IP}:/root/"
scp -i "${SSH_KEY}" -r data "root@${H100_IP}:/root/gemma-probe/"
scp -i "${SSH_KEY}" -r models "root@${H100_IP}:/root/gemma-probe/"

echo "Copied image, data, and models to root@${H100_IP}"

