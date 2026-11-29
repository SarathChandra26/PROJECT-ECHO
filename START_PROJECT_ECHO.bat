@echo off
title PROJECT ECHO - The Enemy Remembers
cd /d "%~dp0"

echo =====================================================
echo   PROJECT ECHO - Offline Windows PC Game Launcher
echo   Three.js + Rapier3D + FastAPI + PyTorch LSTM
echo =====================================================
echo.

REM Locate python.exe directly (avoid pyenv .bat shims and WindowsApps stub)
set "PY_EXE="
if exist "%USERPROFILE%\.pyenv\pyenv-win\versions\3.10.11\python.exe" (
    set "PY_EXE=%USERPROFILE%\.pyenv\pyenv-win\versions\3.10.11\python.exe"
)

if not defined PY_EXE (
    for /f "delims=" %%P in ('where python.exe 2^>nul') do (
        echo %%P | findstr /I "WindowsApps" >nul
        if errorlevel 1 (
            if not defined PY_EXE set "PY_EXE=%%P"
        )
    )
)

if not defined PY_EXE set "PY_EXE=python.exe"

echo [1/3] Checking Python AI Engine: "%PY_EXE%"
"%PY_EXE%" -c "import torch, fastapi, uvicorn; print('PyTorch', torch.__version__, 'ready')"
if errorlevel 1 (
    echo.
    echo [ERROR] Python dependencies missing. Run:
    echo   "%PY_EXE%" -m pip install -r backend\requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo [2/3] Building offline frontend bundle...
    pushd frontend
    call npm run build
    popd
) else (
    echo [2/3] Offline frontend bundle ready.
)

REM Check if port 8000 is already serving PROJECT ECHO
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if not errorlevel 1 (
    echo [3/3] AI Engine already running on http://127.0.0.1:8000
) else (
    echo [3/3] Starting PyTorch LSTM AI Engine on http://127.0.0.1:8000 ...
    start "PROJECT ECHO AI ENGINE" /min "%PY_EXE%" backend\main.py
    echo Waiting for PyTorch LSTM service to initialize...
    powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Milliseconds 400 }; exit 1"
    if errorlevel 1 (
        echo.
        echo [ERROR] PyTorch backend did not respond on http://127.0.0.1:8000/health.
        echo Try running manually in terminal:
        echo   "%PY_EXE%" backend\main.py
        pause
        exit /b 1
    )
)

set "EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
set "EDGE64=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
set "CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe"

if exist "%EDGE%" (
    start "" "%EDGE%" --app=http://127.0.0.1:8000 --window-size=1440,900
) else if exist "%EDGE64%" (
    start "" "%EDGE64%" --app=http://127.0.0.1:8000 --window-size=1440,900
) else if exist "%CHROME%" (
    start "" "%CHROME%" --app=http://127.0.0.1:8000 --window-size=1440,900
) else (
    start "" "http://127.0.0.1:8000"
)

echo.
echo PROJECT ECHO is running!
echo Keep the minimized "PROJECT ECHO AI ENGINE" window open while playing.
powershell -NoProfile -Command "Start-Sleep -Seconds 3" >nul
