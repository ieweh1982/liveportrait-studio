#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x ".venv/bin/python" ] || { echo "请先运行 bash 00_install.sh"; exit 1; }
[ -n "$1" ] || { echo "用法: bash 04_prepare_source.sh /path/to/avatar.png"; exit 1; }
$PY tools/prepare_source.py --input "$1"
