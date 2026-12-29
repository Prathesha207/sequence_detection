@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
for /f "usebackq delims=" %%N in (`powershell -NoProfile -Command "try { (Get-Content 'app.config.json' -Raw | ConvertFrom-Json).appName } catch { 'Sequence Detection' }" 2^>nul`) do set "APP_NAME=%%N"
if "%APP_NAME%"=="" set "APP_NAME=Sequence Detection"
title %APP_NAME% - Build
echo =======================================================
echo     %APP_NAME% Build (Windows Desktop App)
echo =======================================================
cd /d "%~dp0sequence_backend"
powershell -ExecutionPolicy Bypass -File build_windows_desktop.ps1
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Build failed! Please check the logs above.
    pause
    exit /b %ERRORLEVEL%
)
echo.
echo =======================================================
echo Build completed successfully!
echo You can find the installer (.exe) in: sequence_frontend\dist_app
echo =======================================================
pause
