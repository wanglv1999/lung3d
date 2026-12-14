@echo off
rem [LEGACY] Lung3D segmentation GUI, Qt version. The product now ships a
rem browser console instead: run ..\run_console.bat
rem ROOT points at the install dir because .venv lives there.
chcp 65001 >nul
setlocal EnableDelayedExpansion
set "HERE=%~dp0"
set "ROOT=%HERE%.."
set "APP=%HERE%lung3d_gui.py"

set "PYW=%ROOT%\.venv\Scripts\pythonw.exe"
set "PY=%ROOT%\.venv\Scripts\python.exe"

set "PYF="
if exist "%PYW%" set "PYF=%PYW%"
if not defined PYF if exist "%PY%" set "PYF=%PY%"

if not defined PYF (
    echo [ERROR] No Python interpreter found in "%ROOT%\.venv".
    pause
    exit /b 1
)

"%PYF%" -c "import PySide6" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] PySide6 is not installed. Qt programs need it:
    echo     "%PY%" -m pip install PySide6
    pause
    exit /b 1
)

start "" "%PYF%" "%APP%" %*
exit /b 0
