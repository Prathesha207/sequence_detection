@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
for /f "usebackq tokens=1,2 delims=|" %%A in (`powershell -NoProfile -Command "try { $c = Get-Content 'app.config.json' -Raw | ConvertFrom-Json; $s = ($c.appName.ToLower() -replace '[^a-z0-9]+','-').Trim('-'); Write-Output ($c.appName + '|' + $s) } catch { Write-Output 'Sequence Detection|sequence-detection' }" 2^>nul`) do (
    set "APP_NAME=%%A"
    set "APP_SLUG=%%B"
)
if "%APP_NAME%"=="" set "APP_NAME=Sequence Detection"
if "%APP_SLUG%"=="" set "APP_SLUG=sequence-detection"
title %APP_NAME% - Clean Build
echo =======================================================
echo   %APP_NAME% - CLEAN Build (Windows Desktop App)
echo =======================================================
echo.
echo This will clear ALL build caches and create a fresh build.
echo.

REM ── 1. Kill any running backend / frontend processes ──
echo [1/6] Killing stale processes...
if not "%APP_SLUG%"=="" taskkill /F /IM "%APP_SLUG%.exe" 2>nul
taskkill /F /IM "sequence-detection.exe" 2>nul
taskkill /F /IM "backend.exe" 2>nul
timeout /t 1 /nobreak >nul

REM ── 2. Clear Python bytecache ──
echo [2/6] Clearing Python bytecache...
pushd sequence_backend\app
for /d /r %%d in (__pycache__) do (
    if exist "%%d" rd /s /q "%%d" 2>nul
)
del /s /q *.pyc 2>nul
popd

REM ── 3. Clear PyInstaller build artifacts ──
echo [3/6] Clearing PyInstaller build artifacts...
if exist "sequence_backend\build" rd /s /q "sequence_backend\build"
if exist "sequence_backend\dist" rd /s /q "sequence_backend\dist"
if exist "sequence_backend\backend.spec" del /f /q "sequence_backend\backend.spec"

REM ── 4. Clear Electron / Vite build artifacts ──
echo [4/6] Clearing Electron and Vite build artifacts...
if exist "sequence_frontend\dist" rd /s /q "sequence_frontend\dist"
if exist "sequence_frontend\dist_app" rd /s /q "sequence_frontend\dist_app"

REM ── 5. Clear npm cache for frontend ──
echo [5/6] Clearing npm cache...
pushd sequence_frontend
call npm cache clean --force 2>nul
popd

REM ── 6. Run the normal build ──
echo [6/6] Starting fresh build...
echo.
call "%~dp0build.bat"
