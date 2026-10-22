@echo off
rem Start the live shoplifting review system: build the dashboard if needed, run the backend, open the browser.
cd /d "%~dp0"
set HF_HOME=D:\ml-cache\huggingface
set PIP_CACHE_DIR=D:\ml-cache\pip
set HF_HUB_DISABLE_PROGRESS_BARS=1
set TQDM_DISABLE=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if not exist dashboard\dist\index.html (
  echo Building the dashboard...
  pushd dashboard
  call npm install --no-audit --no-fund
  call npm run build
  popd
)
set MODEL=%1
if "%MODEL%"=="" set MODEL=2b
echo Loading the %MODEL% model - the dashboard opens at http://127.0.0.1:8000 (takes ~30 s the first time)
start "" /b cmd /c "timeout /t 25 >nul && start http://127.0.0.1:8000"
python -m backend.app --model %MODEL%
