@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem Lung3D web viewer. Drag a case folder (case_xxx) onto this file, or run it
rem without arguments to pick one. Keep this file ASCII-only: cmd.exe parses
rem .bat in the OEM code page, non-ASCII lines here get mis-parsed.

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv\Scripts\python.exe not found. See INSTALL.md.
  pause
  exit /b 1
)

if "%~1"=="" (
  ".venv\Scripts\python.exe" -u lung3d_local_view.py
) else (
  ".venv\Scripts\python.exe" -u lung3d_local_view.py "%~1"
)

if errorlevel 1 (
  echo.
  echo [viewer exited] code %errorlevel%
  pause
)
