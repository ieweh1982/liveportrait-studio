@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"
echo === LivePortrait Studio 本地安装 (Windows) ===
echo 工程目录: %CD%
echo 说明: 仅一次性下载开源代码与模型权重到本机；运行时不联网、不调用任何云 API。
echo.

where python >nul 2>&1
if errorlevel 1 ( echo [错误] 未找到 Python，请先安装 Python 3.10 并勾选 Add to PATH & goto :fail )
for /f "tokens=2" %%v in ('python -V 2^>^&1') do set PYVER=%%v
echo Python 版本: %PYVER%

if not exist ".venv\Scripts\python.exe" (
  echo [1/5] 创建虚拟环境 .venv ...
  py -3.10 -m venv .venv 2>nul || python -m venv .venv
)
set PY=.venv\Scripts\python.exe
set PIP=.venv\Scripts\python.exe -m pip

echo [2/5] 安装本工程依赖 ...
%PIP% install --upgrade pip
%PIP% install -r requirements-studio.txt || goto :fail

echo [3/5] 准备 vendor 开源工程 ...
if not exist "vendor\FasterLivePortrait\src" (
  where git >nul 2>&1
  if errorlevel 1 ( echo [错误] 未安装 git，请安装 git 或手动把 FasterLivePortrait 解压到 vendor\FasterLivePortrait & goto :fail )
  if not exist "vendor" mkdir vendor
  git clone --depth 1 https://github.com/warmshao/FasterLivePortrait.git vendor\FasterLivePortrait || (
    echo [提示] git 克隆失败。可手动下载 release 整合包解压到 vendor\FasterLivePortrait 后重跑本脚本。
    goto :fail
  )
)
echo [3/5] 安装 vendor 依赖 ...
%PIP% install -r vendor\FasterLivePortrait\requirements_win.txt || goto :fail
%PIP% install onnxruntime-gpu==1.18.0 || echo [提示] onnxruntime-gpu 安装失败，TensorRT 模式仍可用。

echo [4/5] 准备本地模型权重（一次性资产下载，可选离线拷贝） ...
if not exist "vendor\FasterLivePortrait\checkpoints\liveportrait_onnx" (
  echo 尝试从 HuggingFace 下载 ONNX 权重（约 2.1GB）...
  set HF_ENDPOINT=https://hf-mirror.com
  .venv\Scripts\huggingface-cli.exe download warmshao/FasterLivePortrait --local-dir vendor\FasterLivePortrait\checkpoints
  if errorlevel 1 (
    echo [提示] 自动下载失败。请手动把 checkpoints 目录拷贝到:
    echo        %CD%\vendor\FasterLivePortrait\checkpoints
    echo        然后继续运行 01_build_engines.bat
  )
) else (
  echo 权重目录已存在，跳过下载。
)

echo [5/5] 检查 CUDA / TensorRT ...
if not defined TENSORRT_HOME (
  echo [提示] 未设置 TENSORRT_HOME。请安装 TensorRT 8.x 并设置该环境变量后运行 01_build_engines.bat
  echo        CUDA 12.2 + cuDNN 8.9.7 + TensorRT 8.6 为该整合包验证过的组合。
) else (
  echo TENSORRT_HOME=%TENSORRT_HOME%
)

echo.
echo === 安装完成，下一步 ===
echo   1) 01_build_engines.bat        转换 TensorRT 引擎（约数分钟）
echo   2) 把源人像放到 assets\source\portrait.png
echo   3) 03_build_assets.bat          烘焙源图资产（减少运行时运算）
echo   4) 99_verify.bat                环境自检
echo   5) 02_start_live.bat            开播
goto :end

:fail
echo 安装未完成，请按上方提示处理后重新运行。
exit /b 1
:end
endlocal
