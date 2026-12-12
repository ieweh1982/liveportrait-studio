@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo [错误] 请先运行 00_install.bat & exit /b 1 )
echo === 离线烘焙源图资产 ===
%PY% tools\build_assets.py %*
echo 产出见 out\ ，源图质量报告见 out\source_qc.txt
endlocal
