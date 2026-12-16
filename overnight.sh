#!/usr/bin/env bash
# Run from anywhere on the Ubuntu training machine. No activation or edits needed.
set -euo pipefail
cd -P -- "$(dirname -- "$0")"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "Training requires the Ubuntu AMD machine. For a CPU test use python3 -m phase1.train --smoke --cpu." >&2
    exit 1
fi

# ROCr device 0 is the RX 7900 XTX on the pilot host. Hide the integrated GPU
# before importing PyTorch. The preflight also checks the visible device by name.
export ROCR_VISIBLE_DEVICES=0
check_gpu=yes
for arg in "$@"; do
    case "$arg" in --status|--cpu|--help|-h) check_gpu=no ;; esac
done
if [[ "$check_gpu" == yes && ( ! -r /dev/kfd || ! -w /dev/kfd ) ]]; then
    echo "AMD compute device unavailable. Check the Radeon driver and render/video group access, then log in again." >&2
    exit 1
fi

venv="$PWD/.pilot-rocm64"
# ROCm 6.x can fail on the first kernel if a loaded library path contains
# whitespace (ROCm issue 4329). Keep project data and checkpoints in place.
if [[ "$venv" == *[[:space:]]* ]]; then
    venv="$HOME/.local/share/llm-logic-contamination-research/rocm64"
    if [[ "$venv" == *[[:space:]]* ]]; then
        echo "ROCm 6.x needs a library path without spaces. Use a project path without spaces." >&2
        exit 1
    fi
    echo "Project path contains whitespace. Using ROCm environment at $venv"
fi
py="$venv/bin/python"
torch_version='2.8.0+rocm6.4'
numpy_version='1.26.4'

# Reuse the tested environment, including installations made before this launcher.
# A failed or interrupted setup can be retried without a stale readiness marker.
mkdir -p "$venv"
exec 9>"$venv/setup.lock"
flock -n 9 || { echo "Another installation is in progress." >&2; exit 1; }
if [[ ! -x "$py" ]]; then
    /usr/bin/python3 -m venv "$venv" || {
        echo "Ubuntu needs the python3-venv package for one-time setup." >&2
        exit 1
    }
fi

# Inspect installed package metadata without loading any incompatible HIP binaries.
versions=$("$py" - <<'PY'
from importlib.metadata import PackageNotFoundError, version

def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "missing"

print(installed("torch"), installed("numpy"))
PY
)
read -r torch_found numpy_found <<< "$versions"
if [[ "$torch_found" != "$torch_version" ]]; then
    "$py" -m pip install "torch==$torch_version" --index-url https://download.pytorch.org/whl/rocm6.4
fi
if [[ "$numpy_found" != "$numpy_version" ]]; then
    "$py" -m pip install "numpy==$numpy_version"
fi
exec 9>&-

if [[ "$check_gpu" == yes ]]; then
    "$py" - <<'PY'
import sys
try:
    import numpy
    import torch
    from phase1.train import select_device
except ImportError as exc:
    raise SystemExit(f"Could not load the pilot in {sys.prefix}. Check the ROCm 6.4 runtime. {exc}")
if not (torch.version.hip or "").startswith("6.4"):
    raise SystemExit(f"Expected a ROCm 6.4 build of PyTorch, found HIP {torch.version.hip}.")
device = select_device()
if torch.cuda.device_count() != 1:
    raise SystemExit("Expected only the RX 7900 XTX to be visible. Check ROCr device isolation.")
print(f"PyTorch {torch.__version__} | HIP {torch.version.hip} | NumPy {numpy.__version__} | "
      f"{torch.cuda.get_device_name(device)}", flush=True)
# Device enumeration can succeed even when kernel launches fail. Reading the
# result on the host also waits for this operation before the dataset checks.
try:
    offsets = (torch.arange(3, device=device) * 7).tolist()
except RuntimeError as exc:
    props = torch.cuda.get_device_properties(device)
    raise SystemExit(f"GPU kernel check failed before training. "
                     f"GPU {getattr(props, 'gcnArchName', props.name)} | "
                     f"PyTorch path {torch.__file__}\n{exc}") from None
if offsets != [0, 7, 14]:
    raise SystemExit(f"GPU kernel check returned unexpected offsets {offsets}")
PY
fi
exec "$py" -u -m phase1.train "$@"
