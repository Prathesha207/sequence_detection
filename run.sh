#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
APP_NAME="$(python3 -c "import json; print(json.load(open('$SCRIPT_DIR/app.config.json'))['appName'])" 2>/dev/null || echo 'Sequence Detection')"

echo "Starting $APP_NAME Development Servers..."

cd "$SCRIPT_DIR/sequence_backend"
chmod +x run_dev_linux.sh
./run_dev_linux.sh
