#!/usr/bin/env bash
# Lung3D Web 后端 —— Linux 版，对应 run_web.bat
# 用法：./run_web.sh [--host 0.0.0.0] [--port 8000]
# 注意：这是「云端展示」用的轻量后端（requirements-web.txt，不需要 GPU/权重）。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[ERROR] 找不到 $PY"
  echo "        先按 UBUNTU_REBUILD.md 建 .venv 并装依赖。"
  exit 1
fi
exec "$PY" "$HERE/lung3d_api.py" "$@"
