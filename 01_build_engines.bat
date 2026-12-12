@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo === 转换 TensorRT 引擎（本地完成，无云端推理） ===
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo [错误] 请先运行 00_install.bat & exit /b 1 )
if not exist "vendor\FasterLivePortrait\checkpoints\liveportrait_onnx" (
  echo [错误] 缺少 ONNX 权重，请先看 00_install.bat 的离线拷贝提示。 & exit /b 1
)
if defined TENSORRT_HOME (
  echo TENSORRT_HOME=%TENSORRT_HOME%
) else (
  echo [提示] 未设置 TENSORRT_HOME，尝试让脚本自动定位 ...
)
pushd vendor\FasterLivePortrait
if exist "scripts\all_onnx2trt.bat" (
  call scripts\all_onnx2trt.bat
) else (
  echo [提示] 未找到 all_onnx2trt.bat，改用 python 转换脚本 ...
  ..\..\.venv\Scripts\python.exe scripts\onnx2trt.py
)
popd
echo.
echo === 引擎数量 ===
dir /s /b vendor\FasterLivePortrait\checkpoints\*.trt 2>nul | find /c ".trt"
echo 若数量少于 6，说明转换未完成，请检查 TensorRT 8.x 与 grid_sample3d 插件。
echo 下一步: 99_verify.bat
endlocal
