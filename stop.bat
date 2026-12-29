@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
for /f "usebackq delims=" %%N in (`powershell -NoProfile -Command "try { (Get-Content 'app.config.json' -Raw | ConvertFrom-Json).appName } catch { 'Sequence Detection' }" 2^>nul`) do set "APP_NAME=%%N"
if "%APP_NAME%"=="" set "APP_NAME=Sequence Detection"
title Stop %APP_NAME%

where powershell >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] PowerShell is required but was not found.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0sequence_backend\stop_dev_windows.ps1" %*

echo.
pause
