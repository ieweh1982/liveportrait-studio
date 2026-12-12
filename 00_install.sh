#!/usr/bin/env bash
# LivePortrait Studio - macOS/Linux 安装（仅本地资产；运行时无任何云调用）
set -e
cd "$(dirname "$0")"
echo "=== LivePortrait Studio 本地安装 (macOS/Linux) ==="
echo "工程目录: $(pwd)"

PY_BIN="${PY_BIN:-python3.10}"
if ! command -v "$PY_BIN" >/dev/null 2>&1; then PY_BIN=python3; fi
echo "Python: $($PY_BIN -V 2>&1)"

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/4] 创建虚拟环境 ..."
  "$PY_BIN" -m venv .venv
fi
PY=.venv/bin/python
$PY -m pip install --upgrade pip
echo "[2/4] 安装本工程依赖 ..."
$PY -m pip install -r requirements-studio.txt
$PY -m pip install onnxruntime omegaconf insightface scikit-image tqdm colorama munch
# Mac 无 NVIDIA，装 CPU/MPS 版 torch 供 tools/build_assets.py 保存模板；
# Windows 不要这样做，那里必须用 vendor 钉死的 CUDA 版 torch
$PY -m pip install torch

echo "[3/4] 准备 vendor 开源工程 ..."
if [ ! -d "vendor/FasterLivePortrait/src" ]; then
  mkdir -p vendor
  git clone --depth 1 https://github.com/warmshao/FasterLivePortrait.git vendor/FasterLivePortrait || {
    echo "[提示] 克隆失败，请手动把 FasterLivePortrait 解压到 vendor/FasterLivePortrait 后重跑。"
    exit 1
  }
fi

echo "[4/4] 准备本地模型权重（一次性下载，可离线手工拷贝） ..."
CKPT=vendor/FasterLivePortrait/checkpoints
if [ ! -d "$CKPT/liveportrait_onnx" ]; then
  if [ "${SKIP_DOWNLOAD:-0}" = "1" ]; then
    echo "跳过下载（SKIP_DOWNLOAD=1）。请把 checkpoints 手动放到 $CKPT"
  else
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
    .venv/bin/huggingface-cli download warmshao/FasterLivePortrait --local-dir "$CKPT" || \
      echo "[提示] 自动下载失败，请手动拷贝 checkpoints 到 $CKPT"
  fi
else
  echo "权重目录已存在，跳过下载。"
fi

echo
echo "=== 安装完成 ==="
echo "  macOS 无 NVIDIA GPU，TensorRT 不可用，走 ONNX 做功能验证；"
echo "  实时直播请在 Windows + 3060 Ti 上运行 02_start_live.bat。"
echo "  下一步: bash 99_verify.sh"
