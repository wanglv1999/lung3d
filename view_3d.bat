@echo off
rem Lung3D 3D viewer launcher (VTK + Qt)
rem Drag a .nii.gz file or a case folder onto this file.
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=%HERE%runtime\pythonw.exe"
if not exist "%PY%" (
    echo [ERROR] Python runtime not found: %PY%
    pause
    exit /b 1
)
if "%~1"=="" (
    start "" "%PY%" "%HERE%viewer3d.py"
) else (
    start "" "%PY%" "%HERE%viewer3d.py" "%~1"
)
exit /b 0
