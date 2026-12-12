@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo [错误] 请先运行 00_install.bat & exit /b 1 )
%PY% tools\check_env.py
echo.
echo === 回归测试 ===
%PY% -m unittest discover -s tests -v || exit /b 1
echo.
echo 压测 300 帧（本地，无需网络）: .venv\Scripts\python.exe tools\benchmark.py --frames 300
endlocal
