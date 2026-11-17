@echo off
chcp 65001 >nul
setlocal
rem 批量重建：把病例文件夹（或含多个病例的父目录）拖到本文件上即可。
rem 双卡并行，每例独占一张显卡。参数说明见 run_batch_parallel.py 头部。

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python.exe"

if "%~1"=="" (
  echo.
  echo 用法：把病例文件夹拖到本 bat 上，或命令行传参：
  echo    run_batch_parallel.bat "D:\cases\20261117" --output "D:\cases\out" --lobes --vessel-refine --upload-pack
  echo.
  pause
  exit /b 1
)

"%PY%" "%~dp0run_batch_parallel.py" %*
echo.
pause
