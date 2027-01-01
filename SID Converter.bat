@echo off
rem Drop one or more .sid files on this file.
setlocal
title C64 SID Converter
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0"
rem Your own settings, such as: set "SID_SONGLENGTHS=C:\C64Music\DOCUMENTS\Songlengths.md5"
if exist "%~dp0settings.local.bat" call "%~dp0settings.local.bat"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=py"
"%PY%" -m sidconvert.menu %*
echo.
pause
