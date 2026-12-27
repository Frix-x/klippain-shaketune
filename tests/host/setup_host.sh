#!/bin/bash
# Prepare a Klipper or Kalico checkout to run the host tests: build the MCU dictionary and link the modules.
# Usage: setup_host.sh <host_dir>, from a Python environment with the host requirements installed
set -euo pipefail

TESTS_DIR="$(dirname "$(realpath "$0")")"
REPO_DIR="$(realpath "${TESTS_DIR}/../..")"
HOST_DIR="$(realpath "$1")"

# The Linux process target only needs the native compiler
echo "CONFIG_MACH_LINUX=y" > "${HOST_DIR}/.config"
make -C "${HOST_DIR}" olddefconfig
make -C "${HOST_DIR}" out/compile_time_request.o

# Build the C helper once, as hosts started in parallel would otherwise all try to build it
(cd "${HOST_DIR}" && python3 -c "from klippy import chelper; chelper.get_ffi()")

ln -sfn "${REPO_DIR}/shaketune" "${HOST_DIR}/klippy/extras/shaketune"
ln -sf "${TESTS_DIR}/virtual_accelerometer.py" "${HOST_DIR}/klippy/extras/virtual_accelerometer.py"
