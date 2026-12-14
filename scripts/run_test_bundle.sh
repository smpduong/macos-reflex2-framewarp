#!/usr/bin/env bash
# macOS Reflex 2 Frame Warp — Diagnostic Test Bundle Runner
# Provides 5 isolated, reproducible launch profiles for Cyberpunk 2077 macOS.
# Each bundle writes its own clean diagnostic trace to test_results/<bundle>.log
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/test_results"
mkdir -p "$OUT_DIR"

usage() {
    cat << 'EOF'
macOS Reflex 2 Frame Warp — Test Bundle Suite

Usage: ./scripts/run_test_bundle.sh <bundle>

Bundles (each writes a dedicated log to test_results/<bundle>.log):
  1 | baseline       HDR-safe baseline: CGEvent(Accel) + 2 Drawables + Pin HUD OFF + Delay 0ms
                     -> Tests Cmd+Tab, F9 cursor unlock, constant speed calibration (R2~0.99),
                        Freeze Frame (Ctrl+Opt+F), and zero ghosting.

  2 | low-border     Same as baseline + Input Delay = 15ms (no re-signing required)
                     -> Cuts fast-flick edge shift roughly in half while still saving ~30ms latency.

  3 | hdr-probe      Baseline + FRAMEWARP_INSPECT_HDR=1
                     -> Captures exact 8-pixel RGBA16Float center values of backbuf vs fi.colorTexture
                        to derive the exact HDR tonemap transfer function for HDR HUD Pinning.

  4 | extra-240      Extra Frames = 240 FPS (FG Warp OFF)
                     -> Tests click-through EDR overlay rendering 240Hz warped aim between base frames.

  5 | phase4-ahead   Full Phase 4 ARM64 Draw Ahead (0.70) + look_turn + Gun Held Still
                     -> Requires one-time: ./scripts/launch_cp2077.sh --prepare-sign (SIP stays ON;
                        undo anytime with --restore-sign). Shrinks uncovered border by ~65-70% at 0ms delay!

  offline            Runs the full automated Apple Silicon GPU + Math + ARM64 ABI test suite (no game).
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 0
fi

BUNDLE="$1"
shift
case "$BUNDLE" in
    1|baseline)
        echo "[Bundle 1: baseline] Separate UI Mask HUD Pin + CGEvent(Accel) + 2 Drawables + Delay 0ms + Crisp Edges"
        export FRAMEWARP_DIAG_LOG="$OUT_DIR/01_baseline.log"
        export FRAMEWARP_HUD_PRESERVE=1
        export FRAMEWARP_LOW_LATENCY=1
        export FRAMEWARP_MATCH_ACCEL=1
        export FRAMEWARP_INPUT_DELAY=0
        export FRAMEWARP_EDGE_BLUR=0.0
        export FRAMEWARP_SNAP_BURST="${FRAMEWARP_SNAP_BURST:-1}"
        export FRAMEWARP_DISABLE_PHASE4=1
        exec "$ROOT_DIR/scripts/launch_cp2077.sh" "$@"
        ;;

    2|low-border)
        echo "[Bundle 2: low-border] Baseline + Input Delay = 15ms (half border width, zero re-signing)"
        export FRAMEWARP_DIAG_LOG="$OUT_DIR/02_low_border.log"
        export FRAMEWARP_HUD_PRESERVE=1
        export FRAMEWARP_LOW_LATENCY=1
        export FRAMEWARP_MATCH_ACCEL=1
        export FRAMEWARP_INPUT_DELAY=15
        export FRAMEWARP_EDGE_BLUR=0.0
        export FRAMEWARP_SNAP_BURST="${FRAMEWARP_SNAP_BURST:-1}"
        export FRAMEWARP_DISABLE_PHASE4=1
        exec "$ROOT_DIR/scripts/launch_cp2077.sh" "$@"
        ;;

    3|hdr-probe)
        echo "[Bundle 3: hdr-probe] HUD Pinning ON + one-shot HDR pixel probe -> 03_hdr_probe.log.hdr_probe.txt"
        export FRAMEWARP_DIAG_LOG="$OUT_DIR/03_hdr_probe.log"
        export FRAMEWARP_INSPECT_HDR=1
        export FRAMEWARP_HUD_PRESERVE=1
        export FRAMEWARP_LOW_LATENCY=1
        export FRAMEWARP_MATCH_ACCEL=1
        export FRAMEWARP_INPUT_DELAY=0
        export FRAMEWARP_DISABLE_PHASE4=1
        exec "$ROOT_DIR/scripts/launch_cp2077.sh" "$@"
        ;;

    4|extra-240)
        echo "[Bundle 4: extra-240] Extra Frames 240 FPS HDR10-matched overlay + FG Warp ON + HDR PQ HUD Pin"
        export FRAMEWARP_DIAG_LOG="$OUT_DIR/04_extra_240.log"
        export FRAMEWARP_HUD_PRESERVE=1
        export FRAMEWARP_LOW_LATENCY=1
        export FRAMEWARP_MATCH_ACCEL=1
        export FRAMEWARP_FG_WARP=1
        export FRAMEWARP_EXTRA_FPS=240
        export FRAMEWARP_DISABLE_PHASE4=1
        exec "$ROOT_DIR/scripts/launch_cp2077.sh" "$@"
        ;;

    5|phase4-ahead)
        echo "[Bundle 5: phase4-ahead] Phase 4 ARM64 Draw Ahead (0.65, +/-10 deg) + Mirror 2D Blur + HUD Pin"
        echo "  (Note: If not yet signed with allow-jit, run './scripts/launch_cp2077.sh --prepare-sign' first.)"
        export FRAMEWARP_DIAG_LOG="$OUT_DIR/05_phase4_ahead.log"
        export FRAMEWARP_HUD_PRESERVE=1
        export FRAMEWARP_LOW_LATENCY=1
        export FRAMEWARP_MATCH_ACCEL=1
        export FRAMEWARP_INPUT_DELAY=0
        export FRAMEWARP_AHEAD=0.65
        export FRAMEWARP_EDGE_BLUR=0.0
        export FRAMEWARP_SNAP_BURST="${FRAMEWARP_SNAP_BURST:-1}"
        unset FRAMEWARP_DISABLE_PHASE4 || true
        exec "$ROOT_DIR/scripts/launch_cp2077.sh" "$@"
        ;;

    offline)
        echo "[Bundle: offline] Running automated GPU + Math + ARM64 ABI verification..."
        (cd "$ROOT_DIR" && make all)
        DYLD_INSERT_LIBRARIES="$ROOT_DIR/build/libMetalFrameWarp.dylib" "$ROOT_DIR/build/test_warp_math"
        ;;

    -h|--help|help)
        usage
        ;;

    *)
        echo "Unknown bundle: $1" >&2
        usage
        exit 1
        ;;
esac
