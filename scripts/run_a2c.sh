#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python algos/train_a2c.py --config configs/a2c.yaml "$@"
