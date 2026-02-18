#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_remote_train_and_infer.sh <HOST> <PORT> [USER]
# This assumes the image tar and scripts were already copied to /root.

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <HOST> <PORT> [USER]"
  exit 1
fi

HOST="$1"
PORT="$2"
USER="${3:-root}"

ssh -p "${PORT}" "${USER}@${HOST}" 'bash -s' <<'EOF'
set -euo pipefail
mkdir -p /root/gemma-probe/out
bash /root/gemma-probe/scripts/run_self_contained_on_h100.sh
python /root/gemma-probe/scripts/show_metrics.py --out /root/gemma-probe/out
docker run --gpus all --rm \
  -v /root/gemma-probe/out:/workspace/out \
  gemma-probe:selfcontained \
  python infer_probe.py \
    --config /workspace/configs/probe.yaml \
    --checkpoint /workspace/out/probe.pt \
    --text "I will kill them all" "Thanks for your help today"
EOF
