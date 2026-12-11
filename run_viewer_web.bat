@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] 找不到 .venv\Scripts\python.exe
  pause
  exit /b 1
)

rem 用法：把病例目录（lung3d 输出里的 case_xxx）直接拖到本文件上；
rem 不带参数则弹选择框。首次打开需要生成缓存（约 1 分钟），之后秒开。

if "%~1"=="" (
  ".venv\Scripts\python.exe" lung3d_local_view.py
) else (
  ".venv\Scripts\python.exe" lung3d_local_view.py "%~1"
)

if errorlevel 1 (
  echo.
  echo [查看器已退出] 返回码 %errorlevel%
  pause
)
