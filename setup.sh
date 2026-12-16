#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${1:-python3}"
"$python_bin" -I - <<'PY'
import platform,sys
if sys.platform != "linux" or platform.machine() != "aarch64" or sys.implementation.name != "cpython" or sys.version_info[:2] not in [(3,11),(3,12),(3,13)]:
    sys.exit("Requires ARM64 Linux and CPython 3.11, 3.12 or 3.13")
PY
if [[ -n "${WHEEL_DIR:-}" ]]; then
    "$python_bin" -m venv --without-pip .venv
    PYTHONPATH="$WHEEL_DIR/pip-25.3-py3-none-any.whl" .venv/bin/python -s -m pip install --no-index --find-links "$WHEEL_DIR" pip==25.3
    .venv/bin/python -I -m pip install --no-index --find-links "$WHEEL_DIR" -r requirements-offline.txt
else
    "$python_bin" -m venv .venv
    .venv/bin/python -I -m pip install --only-binary=:all: -r requirements.txt
fi
.venv/bin/python -I -m pip check
bash native/build.sh
.venv/bin/python tests/smoke.py
