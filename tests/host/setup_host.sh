#!/bin/bash
# Prepare a Klipper or Kalico checkout for the host tests: build the MCU dictionary and link the recorder of the moves.
# Usage: setup_host.sh <host_dir>, from a Python environment with the host requirements installed
set -euo pipefail

TESTS_DIR="$(dirname "$(realpath "$0")")"
HOST_DIR="$(realpath "$1")"

# The Linux process target only needs the native compiler
echo "CONFIG_MACH_LINUX=y" > "${HOST_DIR}/.config"
make -C "${HOST_DIR}" olddefconfig
make -C "${HOST_DIR}" out/compile_time_request.o

# Build the C helper once, as hosts started in parallel would otherwise all try to build it
(cd "${HOST_DIR}" && python3 -c "from klippy import chelper; chelper.get_ffi()")

ln -sf "${TESTS_DIR}/moves_recorder.py" "${HOST_DIR}/klippy/extras/moves_recorder.py"
