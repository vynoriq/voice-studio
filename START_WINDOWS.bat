@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3.10 to 3.12 is needed: https://www.python.org/downloads/ & pause & exit /b 1)
where ffmpeg >nul 2>nul || echo Note: ffmpeg was not found on PATH. Install it, or set its path in Settings.
if not exist .venv (
  echo First start: installing PyTorch and the voice models' packages. This downloads several GB ...
  python -m venv .venv || goto :fail
  .venv\Scripts\python -m pip install -q --upgrade pip
  where nvidia-smi >nul 2>nul && (
    .venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124 || goto :fail
  ) || (
    .venv\Scripts\python -m pip install torch torchaudio || goto :fail
  )
  .venv\Scripts\python -m pip install -r requirements.txt || goto :fail
)
.venv\Scripts\python -m voicestudio
exit /b 0
:fail
echo Setup failed. See the messages above.
pause
