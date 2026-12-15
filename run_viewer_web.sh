#!/usr/bin/env bash
# Lung3D 网页三维查看器 —— Linux 版，对应 run_viewer_web.bat
# 用法：./run_viewer_web.sh [病例目录或 .nii.gz]（可带 --rebuild / --no-open）
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[ERROR] 找不到 $PY"
  echo "        先按 UBUNTU_REBUILD.md 建 .venv 并装依赖。"
  exit 1
fi
exec "$PY" "$HERE/lung3d_local_view.py" "$@"
