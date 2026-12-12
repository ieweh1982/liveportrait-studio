@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo [错误] 请先运行 00_install.bat & exit /b 1 )
echo === 启动实时直播（全本地推理） ===
echo 前 10 帧为校准，请保持中性表情正视摄像头；按 q 退出。
echo OBS 中请选择名为 "OBS Virtual Camera" 的摄像头源。
echo.
%PY% live_studio.py %*
endlocal
