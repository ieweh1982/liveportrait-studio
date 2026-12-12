#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x ".venv/bin/python" ] || { echo "请先运行 bash 00_install.sh"; exit 1; }
echo "=== 启动（macOS 走 ONNX 验证模式，前 10 帧保持中性表情，按 q 退出）==="
$PY live_studio.py --backend onnx "$@"
