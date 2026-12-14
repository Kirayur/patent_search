#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "${1:-}" = "--quick" ]; then
    python3 -m pip install numpy==2.0.2
else
    python3 -m pip install -r requirements.txt
    python3 -u experiment.py --rebuild
fi
python3 compare.py
python3 explore.py
python3 test_core.py
if [ "${1:-}" != "--quick" ]; then
    python3 benchmark.py
fi
