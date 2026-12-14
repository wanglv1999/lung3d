@echo off
rem [LEGACY] Lung3D 3D viewer, Qt version, console variant.
rem Usage: run_viewer.bat [case_dir | nii.gz file]
rem ROOT points at the install dir because .venv lives there.
chcp 65001 >nul
setlocal EnableDelayedExpansion
set "HERE=%~dp0"
set "ROOT=%HERE%.."
set "APP=%HERE%viewer3d.py"

set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" (where python.exe >nul 2>&1 && set "PY=python.exe")

if not exist "%PY%" (
    echo [ERROR] No Python interpreter found.
    pause
    exit /b 1
)

"%PY%" -c "import PySide6" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] PySide6 is not installed. Qt programs need it:
    echo     "%ROOT%\.venv\Scripts\python.exe" -m pip install PySide6
    pause
    exit /b 1
)

start "" "%PY%" "%APP%" %*
exit /b 0
