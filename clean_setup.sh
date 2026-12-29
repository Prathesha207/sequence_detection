#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
APP_NAME="$(python3 -c "import json; print(json.load(open('$SCRIPT_DIR/app.config.json'))['appName'])" 2>/dev/null || echo 'Sequence Detection')"

echo "======================================================="
echo "      $APP_NAME - Clean Setup (Linux)"
echo "======================================================="
echo ""
echo "This will remove the existing Python virtual environment (.venv)"
echo "and frontend dist build, then perform a fresh setup from scratch."
echo ""

cd "$SCRIPT_DIR/sequence_backend"
chmod +x setup_linux.sh
./setup_linux.sh --clean

echo ""
echo "======================================================="
echo "Clean setup completed successfully!"
echo "To start the application, simply execute ./run.sh"
echo "======================================================="
