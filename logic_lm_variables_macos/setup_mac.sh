#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != Darwin ]]; then
  echo 'This installer is for macOS.'; exit 1
fi
PYTHON="${PYTHON:-python3}"
if [[ ! -d .venv ]]; then
  "$PYTHON" -c 'import sys,platform; print(sys.version, platform.machine()); assert platform.machine()=="arm64", "Use native Apple Silicon Python, not Rosetta or Intel Python"; assert (3,10)<=sys.version_info[:2]<=(3,14), "Use Python 3.12 recommended (3.10–3.14 supported)"'
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip freeze > installed_versions.txt
.venv/bin/python -c 'import torch; print("PyTorch:", torch.__version__); print("MPS built:", torch.backends.mps.is_built()); print("MPS available:", torch.backends.mps.is_available()); assert torch.backends.mps.is_available(), "MPS unavailable: see README for CPU option"; x=torch.ones(3,device="mps"); print("Metal tensor:", x)'
echo 'Setup complete. Run bash run_training.sh --epochs 1 --smoke-test --out runs/smoke to check the full training path.'
