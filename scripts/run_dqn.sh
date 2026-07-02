#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python algos/train_dqn.py --config configs/dqn.yaml "$@"
