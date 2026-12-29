@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
for /f "usebackq delims=" %%N in (`powershell -NoProfile -Command "try { (Get-Content 'app.config.json' -Raw | ConvertFrom-Json).appName } catch { 'Sequence Detection' }" 2^>nul`) do set "APP_NAME=%%N"
if "%APP_NAME%"=="" set "APP_NAME=Sequence Detection"
title %APP_NAME% - Clean Setup

echo =======================================================
echo      %APP_NAME% - Clean Setup (Windows)
echo =======================================================
echo.
echo This will remove the existing Python virtual environment (.venv)
echo and perform a completely clean, fresh installation from scratch.
echo.
echo Press any key to start clean setup, or close this window to cancel.
pause >nul
echo.

where powershell >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] PowerShell is required to run the automated setup but was not found.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0sequence_backend\setup_windows.ps1" -Clean
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo =======================================================
    echo [ERROR] Clean setup encountered an issue. Review the logs above.
    echo =======================================================
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo =======================================================
echo [SUCCESS] Clean setup completed successfully!
echo To launch %APP_NAME%, simply double-click run.bat
echo =======================================================
pause
