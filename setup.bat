@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo 请先安装 Python 3.12，并启用 Python Launcher。
  pause
  exit /b 1
)
py -3.12 -m venv .venv
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements-lock.txt
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" scripts\train.py
if errorlevel 1 goto :failed
echo 环境配置完成。双击 start.bat 启动系统。
pause
exit /b 0
:failed
echo 配置失败，请检查上方错误信息。
pause
exit /b 1
