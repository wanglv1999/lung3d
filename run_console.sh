#!/usr/bin/env bash
# Lung3D 重建控制台（浏览器界面）—— Linux 版，对应 run_console.bat
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[ERROR] 找不到 $PY"
  echo "        先按 UBUNTU_REBUILD.md 建 .venv 并装依赖。"
  exit 1
fi
exec "$PY" "$HERE/lung3d_console.py" "$@"
