#!/usr/bin/env bash
set -euo pipefail

python3 -m pip install --upgrade pip setuptools wheel

if ! python3 - <<'PY'
import importlib.util
mods = ["torch", "torchvision"]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
raise SystemExit(1 if missing else 0)
PY
then
  python3 -m pip install torch torchvision
fi

python3 -m pip install -r requirements.txt
