#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$SCRIPT_DIR"
APP_NAME="$(python3 -c "import json; print(json.load(open('$SCRIPT_DIR/app.config.json'))['appName'])" 2>/dev/null || echo 'Sequence Detection')"
APP_SLUG="$(python3 -c "import json, re; c=json.load(open('$SCRIPT_DIR/app.config.json')); print(re.sub(r'[^a-z0-9]+','-',c['appName'].lower()).strip('-'))" 2>/dev/null || echo 'sequence-detection')"

echo "======================================================="
echo "   $APP_NAME - CLEAN Build (Linux Desktop App)"
echo "======================================================="
echo ""
echo "This will clear ALL build caches and create a fresh build."
echo ""

echo "[1/5] Stopping stale processes..."
pkill -f "$APP_SLUG" 2>/dev/null || true
pkill -f "sequence-detection" 2>/dev/null || true
pkill -f "dist/backend/backend" 2>/dev/null || true
sleep 1

echo "[2/5] Clearing Python bytecache..."
find "$SCRIPT_DIR/sequence_backend/app" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$SCRIPT_DIR/sequence_backend/app" -type f -name "*.pyc" -delete 2>/dev/null || true

echo "[3/5] Clearing PyInstaller build artifacts..."
rm -rf "$SCRIPT_DIR/sequence_backend/build" "$SCRIPT_DIR/sequence_backend/dist" "$SCRIPT_DIR/sequence_backend/backend.spec"

echo "[4/5] Clearing Electron and Vite build artifacts..."
rm -rf "$SCRIPT_DIR/sequence_frontend/dist" "$SCRIPT_DIR/sequence_frontend/dist_app"

echo "[5/5] Starting fresh Linux desktop build..."
echo ""
chmod +x "$SCRIPT_DIR/build.sh" "$SCRIPT_DIR/sequence_backend/build_linux_desktop.sh"
exec "$SCRIPT_DIR/build.sh"
