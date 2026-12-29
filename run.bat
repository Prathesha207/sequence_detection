@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
for /f "usebackq delims=" %%N in (`powershell -NoProfile -Command "try { (Get-Content 'app.config.json' -Raw | ConvertFrom-Json).appName } catch { 'Sequence Detection' }" 2^>nul`) do set "APP_NAME=%%N"
if "%APP_NAME%"=="" set "APP_NAME=Sequence Detection"
title %APP_NAME%

where powershell >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] PowerShell is required to launch %APP_NAME% but was not found.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0sequence_backend\run_dev_windows.ps1" %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo =======================================================
    echo [ERROR] Failed to start %APP_NAME%. Review logs above.
    echo =======================================================
    pause
    exit /b %ERRORLEVEL%
)

echo.
pause
