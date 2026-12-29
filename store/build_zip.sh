#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="${ROOT_DIR}/extension"
DIST_DIR="${ROOT_DIR}/dist"

VERSION="$(node -e "console.log(JSON.parse(require('fs').readFileSync('${EXT_DIR}/manifest.json', 'utf8')).version)")"
OUT_ZIP="${DIST_DIR}/spamgram-extension-v${VERSION}.zip"

mkdir -p "${DIST_DIR}"
rm -f "${OUT_ZIP}"

(
  cd "${EXT_DIR}"
  zip -r "${OUT_ZIP}" \
    manifest.json \
    background.js \
    content.js \
    content.css \
    hook.js \
    popup.html \
    popup.js \
    popup.css \
    PRIVACY.md \
    icons/16.png \
    icons/32.png \
    icons/48.png \
    icons/128.png \
    -x "*.DS_Store"
)

echo "Built ${OUT_ZIP} ($(du -h "${OUT_ZIP}" | awk '{print $1}'))"
