#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x ".venv/bin/python" ] || { echo "请先运行 bash 00_install.sh"; exit 1; }
echo "=== 离线烘焙源图资产 ==="
$PY tools/build_assets.py --backend onnx "$@"
echo "产出见 out/ ，质量报告见 out/source_qc.txt"
