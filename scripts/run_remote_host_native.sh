#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_remote_host_native.sh <HOST> <PORT> [USER]

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <HOST> <PORT> [USER]"
  exit 1
fi

HOST="$1"
PORT="$2"
USER="${3:-root}"

ssh -p "${PORT}" "${USER}@${HOST}" 'bash -s' <<'EOF'
set -euo pipefail
cd /root/gemma-probe
pip3 install -r requirements.txt
python3 train_probe.py --config configs/probe.remote.yaml
python3 infer_probe.py --config configs/probe.remote.yaml --checkpoint /root/gemma-probe/out/probe.pt --text "I will kill them all" "Thanks for your help today"
python3 scripts/show_metrics.py --out /root/gemma-probe/out
EOF
