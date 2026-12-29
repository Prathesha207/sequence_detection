@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
for /f "usebackq delims=" %%N in (`powershell -NoProfile -Command "try { (Get-Content 'app.config.json' -Raw | ConvertFrom-Json).appName } catch { 'Sequence Detection' }" 2^>nul`) do set "APP_NAME=%%N"
if "%APP_NAME%"=="" set "APP_NAME=Sequence Detection"
title %APP_NAME% Setup

echo =======================================================
echo        %APP_NAME% Setup (Windows)
echo =======================================================
echo.

where powershell >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] PowerShell is required to run the automated setup but was not found.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0sequence_backend\setup_windows.ps1" %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo =======================================================
    echo [ERROR] Setup encountered an issue. Review the logs above.
    echo =======================================================
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo =======================================================
echo [SUCCESS] Setup completed successfully!
echo To launch %APP_NAME%, simply double-click run.bat
echo =======================================================
pause
