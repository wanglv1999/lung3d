@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem Lung3D reconstruction console (browser UI).
rem Keep this file ASCII-only: cmd.exe parses .bat in the OEM code page,
rem non-ASCII lines here get mis-parsed and executed as commands.

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv\Scripts\python.exe not found. See INSTALL.md.
  pause
  exit /b 1
)

echo Starting Lung3D console... the browser will open automatically.
echo Close this window to stop the server.
echo.

".venv\Scripts\python.exe" -u lung3d_console.py
if errorlevel 1 (
  echo.
  echo [console exited] code %errorlevel%
  pause
)
