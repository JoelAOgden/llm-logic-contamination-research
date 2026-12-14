#!/usr/bin/env bash
# Run from anywhere on the Ubuntu training machine. No edits or arguments needed.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "Training requires the Ubuntu AMD machine. For a CPU test use python3 -m phase1.train --smoke --cpu." >&2
    exit 1
fi
if [[ ! -r /dev/kfd || ! -w /dev/kfd ]]; then
    echo "AMD compute device unavailable. Check the Radeon driver and render/video group access, then log in again." >&2
    exit 1
fi
venv="$PWD/.pilot-rocm"
py="$venv/bin/python"
if [[ ! -e "$venv/.ready" ]]; then
    # Serialize setup too, since first-time wheel installation can take several minutes.
    mkdir -p "$venv"
    exec 9>"$venv/setup.lock"
    flock -n 9 || { echo "Another installation is in progress." >&2; exit 1; }
    tag=$(/usr/bin/python3 -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
    if [[ "$tag" != cp310 && "$tag" != cp312 ]]; then
        echo "This launcher targets the system Python in Ubuntu 22.04 or 24.04." >&2
        exit 1
    fi
    /usr/bin/python3 -m venv "$venv" || {
        echo "Ubuntu needs the python3-venv package for one-time setup." >&2
        exit 1
    }
    repo='https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2'
    suffix="${tag}-${tag}-linux_x86_64.whl"
    "$py" -m pip install --upgrade pip
    "$py" -m pip install numpy==1.26.4 \
        "$repo/triton-3.5.1%2Brocm7.2.0.gita272dfa8-$suffix" \
        "$repo/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-$suffix"
    "$py" -c 'from phase1.train import select_device; select_device()'
    touch "$venv/.ready"
    exec 9>&-
fi
exec "$py" -u -m phase1.train "$@"
