#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
exec "${NHABE_PYTHON:-python}" src/03_du_bao/scripts/demo_april.py
