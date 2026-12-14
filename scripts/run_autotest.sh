#!/usr/bin/env bash
# Standardized Automated Camera-Sweep Test Suite for Cyberpunk 2077 (macOS Reflex 2 Frame Warp).
# Launch Cyberpunk 2077 once and load into gameplay, then run this script from Terminal:
#   ./scripts/run_autotest.sh                 # Run all 5 standardized maneuvers + scorecard
#   ./scripts/run_autotest.sh --ab-ahead      # A/B compare Draw Ahead 0.00 vs 0.65 in one session!
#   ./scripts/run_autotest.sh --ab-warp       # A/B compare Frame Warp OFF vs ON in one session!
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -x "$ROOT_DIR/build/fw_autotest" ]]; then
    echo "[Autotest] Building build/fw_autotest..."
    make autotest
fi

STAMP="auto_$(date +%Y%m%d_%H%M%S)"
PREFIX="$STAMP"
PASS_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            PREFIX="$2"
            PASS_ARGS+=("$1" "$2")
            shift 2
            ;;
        *)
            PASS_ARGS+=("$1")
            shift
            ;;
    esac
done

# Ensure --prefix is always passed so analyzer matches the exact run
if [[ "$PREFIX" == "$STAMP" ]]; then
    PASS_ARGS=("--prefix" "$PREFIX" "${PASS_ARGS[@]}")
fi

"$ROOT_DIR/build/fw_autotest" "${PASS_ARGS[@]}"
echo ""
echo "[Autotest] Computing sub-pixel phase-correlation scorecard..."
python3 "$ROOT_DIR/scripts/analyze_bursts.py" "$PREFIX"
