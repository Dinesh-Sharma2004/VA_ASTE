#!/usr/bin/env bash
set -euo pipefail

python3 -m aste.run --config config.yaml --mode train
