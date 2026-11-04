@echo off
rem ===================================================================
rem  Chest reconstruction + publish to phone.
rem  Drag a DICOM case folder onto this .bat, or run:
rem    chest_publish.bat "F:\path\to\case_folder"
rem  ASCII only on purpose: cmd.exe mangles UTF-8 batch files.
rem ===================================================================
setlocal
set "PY=E:\lung3D\04_环境\app_venv\Scripts\python.exe"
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
  echo   It will: reconstruct chest (bones/lung/vessels/esophagus)
  echo            ^> archive ^> upload ^> generate QR code
  echo   Output : E:\lung3d_chest\archive\
  echo.
  pause
  exit /b 1
)

echo.
echo   Case   : %~1
echo   Python : %PY%
echo.

"%PY%" "%HERE%chest_publish.py" --dicom "%~1" %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
  echo   [OK] done. See E:\lung3d_chest\archive\
) else (
  echo   [FAIL] exit code %RC%
)
pause
