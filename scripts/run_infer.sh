#!/usr/bin/env bash
set -euo pipefail

python3 -m aste.run --config config.yaml --mode infer --sentence "The room was fine but the staff was rude"
