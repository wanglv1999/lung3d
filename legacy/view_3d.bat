@echo off
rem [LEGACY] Lung3D 3D viewer, Qt version. The product no longer uses Qt.
rem Reconstruct/view with the browser instead: ..\run_console.bat / ..\run_viewer_web.bat
rem ROOT points at the install dir because .venv lives there.
setlocal
set "HERE=%~dp0"
set "ROOT=%HERE%.."
set "PY=%ROOT%\.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=%ROOT%\runtime\pythonw.exe"
if not exist "%PY%" (
    echo [ERROR] Python runtime not found: %PY%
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

if "%~1"=="" (
    start "" "%PY%" "%HERE%viewer3d.py"
) else (
    start "" "%PY%" "%HERE%viewer3d.py" "%~1"
)
exit /b 0
