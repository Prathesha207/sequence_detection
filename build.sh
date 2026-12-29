#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
APP_NAME="$(python3 -c "import json; print(json.load(open('$SCRIPT_DIR/app.config.json'))['appName'])" 2>/dev/null || echo 'Sequence Detection')"

echo "======================================================="
echo "   $APP_NAME Build (Linux Desktop App)"
echo "======================================================="

cd "$SCRIPT_DIR/sequence_backend"
chmod +x build_linux_desktop.sh
./build_linux_desktop.sh

echo ""
echo "======================================================="
echo "Build completed successfully!"
echo "You can find the AppImage and .deb files in:"
echo "sequence_frontend/dist_app"
echo "======================================================="
