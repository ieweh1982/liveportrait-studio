@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo [错误] 请先运行 00_install.bat & exit /b 1 )
if "%~1"=="" ( echo 用法: 04_prepare_source.bat "D:\img\my_avatar.png" [--enhance gfpgan --enhance-model E:\weights\GFPGANv1.4.pth] & exit /b 1 )
set "INPUT=%~1"
shift
%PY% tools\prepare_source.py --input "%INPUT%" %1 %2 %3 %4 %5
endlocal
