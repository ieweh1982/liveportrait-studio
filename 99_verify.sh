#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x ".venv/bin/python" ] || { echo "请先运行 bash 00_install.sh"; exit 1; }
$PY tools/check_env.py
echo
echo "=== 回归测试 ==="
$PY -m unittest discover -s tests -v
echo
echo "本地压测: $PY tools/benchmark.py --frames 300 --backend onnx"
