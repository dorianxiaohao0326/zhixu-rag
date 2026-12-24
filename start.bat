@echo off
setlocal
cd /d "%~dp0"
if "%HOST%"=="" set HOST=127.0.0.1
if "%PORT%"=="" set PORT=8000

where py >nul 2>nul
if %errorlevel%==0 (
  set PYTHON=py -3
) else (
  set PYTHON=python
)

if not exist ".venv\Scripts\python.exe" (
  echo 正在创建 Python 虚拟环境 .venv ...
  %PYTHON% -m venv .venv
  if errorlevel 1 goto :error
)

echo 正在检查并安装依赖 ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt
if errorlevel 1 goto :error

echo 正在检查本地 Embedding 模型 ...
".venv\Scripts\python.exe" scripts\download_model.py --output "%CD%\models\bge-small-zh-v1.5"
if errorlevel 1 goto :error

if not exist data mkdir data
if "%RAG_DATA_DIR%"=="" set RAG_DATA_DIR=%CD%\data
if "%RAG_MODEL_DIR%"=="" set RAG_MODEL_DIR=%CD%\models\bge-small-zh-v1.5
if "%RAG_COOKIE_PATH%"=="" set RAG_COOKIE_PATH=/
set PYTHONPATH=%CD%\backend;%PYTHONPATH%

echo.
echo 知序本地版启动中：http://localhost:%PORT%
echo 首次使用请注册本地账号，再到设置页填写自己的 API Key。
echo 按 Ctrl+C 停止。
echo.
".venv\Scripts\python.exe" -m uvicorn app.main:app --app-dir backend --host %HOST% --port %PORT%
exit /b %errorlevel%

:error
echo.
echo 启动失败，请根据上面的错误信息检查 Python、网络或依赖安装情况。
pause
exit /b 1
