#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
python -m va_aste.infer \
  --checkpoint outputs_va/best_va_aste.pt \
  --text "The room was fine but the staff was rude" \
  --id sample-1
