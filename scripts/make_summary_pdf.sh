#!/usr/bin/env bash
# Prints docs/summary.html to docs/summary.pdf with Chrome.
set -euo pipefail
cd "$(dirname "$0")/.."
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
url="$(python3 -c 'import pathlib; print(pathlib.Path("docs/summary.html").resolve().as_uri())')"
"$chrome" --headless --disable-gpu --user-data-dir="$(mktemp -d)" --no-pdf-header-footer \
  --print-to-pdf="$PWD/docs/summary.pdf" "$url" 2>/dev/null
