@echo off
setlocal
cd /d "%~dp0"

set "PY_CMD="
where python >nul 2>&1
if not errorlevel 1 (
  set "PY_CMD=python"
) else (
  where py >nul 2>&1
  if not errorlevel 1 (
    set "PY_CMD=py -3"
  )
)

if "%PY_CMD%"=="" (
  echo [ERROR] Python 3 was not found in PATH.
  echo Please install Python 3.10+ from https://www.python.org/downloads/
  pause
  exit /b 1
)

echo Starting CV Folder Sorter...
%PY_CMD% server.py --open-browser %*
if errorlevel 1 (
  echo.
  echo [ERROR] Server exited with an error.
  pause
  exit /b 1
)
