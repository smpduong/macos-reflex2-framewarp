#!/usr/bin/env bash
# Lightweight live macOS screen capture helper for inspecting real WindowServer / HDR / overlay output.
# Usage:
#   ./scripts/live_capture.sh                 # Capture 1 screenshot immediately into test_results/live_screen/
#   ./scripts/live_capture.sh 5 1.0           # Capture 5 screenshots, 1.0s apart
# Note: Requires macOS Screen Recording permission for the terminal/host app on first run.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT}/test_results/live_screen"
mkdir -p "${OUT_DIR}"

COUNT="${1:-1}"
INTERVAL="${2:-1.0}"
STAMP="$(date +%Y%m%d_%H%M%S)"

for ((i = 1; i <= COUNT; i++)); do
    OUT_FILE="${OUT_DIR}/screen_${STAMP}_$(printf '%02d' "$i").png"
    # -x = silent (no shutter sound), -t png = lossless PNG
    if screencapture -x -t png "${OUT_FILE}"; then
        # Downscale gently to max 1600px wide so vision inspection is crisp and fast
        sips -Z 1600 "${OUT_FILE}" >/dev/null 2>&1 || true
        echo "[LiveCapture] Saved ${OUT_FILE}"
    else
        echo "[LiveCapture] screencapture failed — grant Screen Recording permission in System Settings -> Privacy & Security -> Screen & System Audio Recording." >&2
        exit 1
    fi
    if (( i < COUNT )); then
        sleep "${INTERVAL}"
    fi
done
