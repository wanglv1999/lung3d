#!/usr/bin/env bash
# Lung3D 命令行重建 —— Linux 版，对应 run_lung3d.bat
# 用法：./run_lung3d.sh --input <DICOM目录> --output <输出目录> [--device cuda]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[ERROR] 找不到 $PY"
  echo "        先按 UBUNTU_REBUILD.md 建 .venv 并装依赖。"
  exit 1
fi
exec "$PY" "$HERE/lung3d_reconstruct.py" "$@"
