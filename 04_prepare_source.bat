@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo [错误] 请先运行 00_install.bat & exit /b 1 )
if "%~1"=="" ( echo 用法: 04_prepare_source.bat "D:\img\my_avatar.png" & exit /b 1 )
%PY% tools\prepare_source.py --input "%~1"
endlocal
