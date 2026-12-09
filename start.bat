@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 请先运行 setup.bat 安装 Python 环境和依赖。
  pause
  exit /b 1
)
if not exist "models\selected_model.joblib" (
  ".venv\Scripts\python.exe" scripts\train.py
  if errorlevel 1 goto :failed
)
start "" "http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
exit /b %errorlevel%
:failed
echo 训练失败，请检查终端错误信息。
pause
exit /b 1
