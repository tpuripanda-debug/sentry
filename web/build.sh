#!/usr/bin/env bash
# Builds the static live demo into web/dist: the page, plus the unmodified
# sentry package from src/ and the browser driver, with a manifest the
# page uses to load them into Pyodide.
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf web/dist
mkdir -p web/dist/py
cp web/index.html web/dist/
cp web/driver.py web/dist/py/
cp -R src/sentry web/dist/py/sentry
find web/dist/py -name "__pycache__" -type d -prune -exec rm -rf {} +

( cd web/dist/py && find . -name "*.py" | sed 's|^\./||' | sort ) \
  | awk 'BEGIN{printf "["} {printf "%s\"%s\"", (NR>1?",":""), $0} END{print "]"}' \
  > web/dist/py/manifest.json

echo "built web/dist with $(grep -o '\.py' web/dist/py/manifest.json | wc -l | tr -d ' ') python files"
