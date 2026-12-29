#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
APP_NAME="$(python3 -c "import json; print(json.load(open('$SCRIPT_DIR/app.config.json'))['appName'])" 2>/dev/null || echo 'Sequence Detection')"

echo "======================================================="
echo "         $APP_NAME Setup (Linux)"
echo "======================================================="
echo ""

cd "$SCRIPT_DIR/sequence_backend"
chmod +x setup_linux.sh
./setup_linux.sh "$@"

echo ""
echo "======================================================="
echo "Setup completed successfully!"
echo "To start the application, simply execute ./run.sh"
echo "======================================================="
