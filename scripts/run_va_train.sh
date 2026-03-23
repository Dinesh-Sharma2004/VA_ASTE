#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
MPLCONFIGDIR=/tmp/matplotlib python -m va_aste.train --config va_config.yaml
