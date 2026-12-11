@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] 找不到 .venv\Scripts\python.exe
  echo         本机虚拟环境缺失，请先按 INSTALL.md 部署。
  pause
  exit /b 1
)

echo 正在启动 Lung3D 重建控制台（浏览器会自动打开）…
echo 关闭本窗口即停止服务。
echo.

".venv\Scripts\python.exe" lung3d_console.py
if errorlevel 1 (
  echo.
  echo [控制台已退出] 返回码 %errorlevel%
  pause
)
