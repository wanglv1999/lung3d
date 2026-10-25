@echo off
rem ===================================================================
rem  Drag a DICOM case folder onto this file to reconstruct + publish.
rem  ASCII only on purpose: cmd.exe mangles UTF-8 batch files.
rem ===================================================================
setlocal
set "PY=C:\Users\USERNAME\AppData\Local\Programs\Lung3D\.venv\Scripts\python.exe"
set "HERE=%~dp0"

if not exist "%PY%" (
  echo [ERR] Python not found: %PY%
  pause
  exit /b 1
)

if "%~1"=="" (
  echo.
  echo   Usage: drag a DICOM case folder onto this .bat
  echo.
  echo   Or run it from a terminal:
  echo     lung3d_publish.bat "F:\path\to\case_folder"
  echo.
  pause
  exit /b 1
)

echo.
echo   Case   : %~1
echo   Python : %PY%
echo.

"%PY%" "%HERE%lung3d_publish.py" --dicom "%~1" %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
  echo   [OK] done. See E:\lung3d_publish\archive\
) else (
  echo   [FAIL] exit code %RC%
)
pause
