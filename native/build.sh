#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
arch="$(uname -m)"
mkdir -p kernels
cc -O3 -fPIC -shared -ffp-contract=off native/exact_kernels.c -o "kernels/exact_${arch}.so"
cc -O3 -fPIC -shared native/speed.c -o "kernels/speed_${arch}.so"
