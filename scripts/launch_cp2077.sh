#!/usr/bin/env bash
# macOS Reflex 2 Frame Warp — Steam Cyberpunk 2077 Launcher & Preflight Helper
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PROBE_LIB="$ROOT_DIR/build/libMetalFrameWarpProbe.dylib"
WARP_LIB="$ROOT_DIR/build/libMetalFrameWarp.dylib"
SCANNER="$ROOT_DIR/scripts/scan_cp2077_arm64.py"

MODE="run"
CUSTOM_GAME_DIR=""
SKIP_INTRO=1

EXTRA_GAME_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)         MODE="check"; shift ;;
        --probe)         MODE="probe"; shift ;;
        --scan)          MODE="scan"; shift ;;
        --prepare-sign)  MODE="prepare-sign"; shift ;;
        --restore-sign)  MODE="restore-sign"; shift ;;
        --no-skip-intro) SKIP_INTRO=0; shift ;;
        --game-dir)      CUSTOM_GAME_DIR="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--check | --probe | --scan | --prepare-sign | --restore-sign] [--no-skip-intro] [--game-dir PATH] [extra Cyberpunk args...]"
            echo "  (default)        Launch Cyberpunk 2077 with libMetalFrameWarp.dylib (skips intro videos)"
            echo "  --no-skip-intro  Keep Cyberpunk's startup intro videos and breach screen"
            echo "  --check          Inspect Cyberpunk 2077 binary path, UUID, and code-signing entitlements"
            echo "  --probe          Phase 0: Launch with read-only MetalFX diagnostic probe -> probe.log"
            echo "  --scan           Phase 4: Scan ARM64 Mach-O binary for look_turn / camera hooks"
            echo "  --prepare-sign   Ad-hoc re-sign local Steam binary with allow-jit for Phase 4 Draw Ahead (keeps SIP ON)"
            echo "  --restore-sign   Restore original CDPR-signed binary from .orig_backup"
            exit 0 ;;
        *) EXTRA_GAME_ARGS+=("$1"); shift ;;
    esac
done

[[ "${FRAMEWARP_NO_SKIP_INTRO:-0}" == "1" ]] && SKIP_INTRO=0

GAME_ARGS=()
if [[ "$SKIP_INTRO" -eq 1 ]]; then
    # Skips unskippable startup intro/warning videos, "Press Space to Breach", and loading-screen Bink videos
    GAME_ARGS+=(-skipStartScreen -noBinksOnLoadingScreens)
fi
for arg in "${EXTRA_GAME_ARGS[@]+"${EXTRA_GAME_ARGS[@]}"}"; do
    # Avoid duplicating flags already added by SKIP_INTRO
    if [[ "$arg" != "-skipStartScreen" && "$arg" != "-noBinksOnLoadingScreens" ]]; then
        GAME_ARGS+=("$arg")
    fi
done

find_cp2077_bin() {
    local candidates=()
    if [[ -n "$CUSTOM_GAME_DIR" ]]; then
        candidates+=("$CUSTOM_GAME_DIR")
    fi
    candidates+=(
        "$HOME/Library/Application Support/Steam/steamapps/common/Cyberpunk 2077"
        "/Users/Shared/Steam/steamapps/common/Cyberpunk 2077"
        "/Applications/Cyberpunk 2077.app"
    )
    # Also scan any external volumes with a SteamLibrary
    for vol in /Volumes/*; do
        [[ -d "$vol/SteamLibrary/steamapps/common/Cyberpunk 2077" ]] && \
            candidates+=("$vol/SteamLibrary/steamapps/common/Cyberpunk 2077")
    done

    for base in "${candidates[@]}"; do
        if [[ -x "$base" && -f "$base" ]]; then
            echo "$base"; return 0
        fi
        # Standard macOS .app bundle layouts inside Steam directory
        for p in \
            "$base/Cyberpunk 2077.app/Contents/MacOS/Cyberpunk2077" \
            "$base/Cyberpunk2077.app/Contents/MacOS/Cyberpunk2077" \
            "$base/Contents/MacOS/Cyberpunk2077" \
            "$base/Cyberpunk 2077.app/Contents/MacOS/Cyberpunk 2077"; do
            if [[ -x "$p" ]]; then
                echo "$p"; return 0
            fi
        done
    done
    return 1
}

CP_BIN="$(find_cp2077_bin || true)"
if [[ -z "$CP_BIN" ]]; then
    echo "[FrameWarp] Could not find installed macOS Cyberpunk 2077 binary yet."
    echo "            Wait for Steam to finish installing, or pass: --game-dir \"/path/to/Cyberpunk 2077\""
    exit 1
fi

echo "[FrameWarp] Found Cyberpunk 2077 binary:"
echo "            $CP_BIN"

check_entitlements() {
    echo ""
    echo "--- Code Signing & Entitlements ---"
    codesign -dv --verbose=2 "$CP_BIN" 2>&1 | grep -E "Identifier=|Format=|Signature=|Runtime|flags=" || true
    local ents
    ents="$(codesign -d --entitlements - --xml "$CP_BIN" 2>/dev/null || true)"
    if echo "$ents" | grep -q "allow-dyld-environment-variables"; then
        echo "  [OK] allow-dyld-environment-variables present"
    else
        echo "  [NOTE] allow-dyld-environment-variables NOT present (may need --prepare-sign for DYLD_INSERT_LIBRARIES)"
    fi
    if echo "$ents" | grep -q "disable-library-validation"; then
        echo "  [OK] disable-library-validation present"
    else
        echo "  [NOTE] disable-library-validation NOT present (may need --prepare-sign)"
    fi
    if echo "$ents" | grep -q "allow-jit"; then
        echo "  [OK] allow-jit present (Phase 4 ARM64 Draw Ahead ready!)"
    else
        echo "  [NOTE] allow-jit NOT present (Phases 0-3 work out of the box; run --prepare-sign for Phase 4 Draw Ahead)"
    fi
}

case "$MODE" in
    check)
        file "$CP_BIN"
        otool -l "$CP_BIN" | grep -A2 LC_UUID || true
        check_entitlements
        echo ""
        echo "Steam Launch Option (alternative to running this script directly):"
        echo "  DYLD_INSERT_LIBRARIES=\"$WARP_LIB\" %command%"
        exit 0
        ;;

    scan)
        python3 "$SCANNER" "$CP_BIN" --out "$ROOT_DIR/cp2077_arm64_offsets.json"
        exit 0
        ;;

    prepare-sign)
        local_ent="$ROOT_DIR/build/cp2077_mod.entitlements"
        mkdir -p "$ROOT_DIR/build"
        cat > "$local_ent" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.cs.allow-dyld-environment-variables</key>
    <true/>
    <key>com.apple.security.cs.disable-library-validation</key>
    <true/>
    <key>com.apple.security.cs.allow-jit</key>
    <true/>
    <key>com.apple.security.cs.allow-unsigned-executable-memory</key>
    <true/>
</dict>
</plist>
EOF
        if [[ ! -f "${CP_BIN}.orig_backup" ]]; then
            echo "[FrameWarp] Backing up original binary to ${CP_BIN}.orig_backup"
            cp -p "$CP_BIN" "${CP_BIN}.orig_backup"
        fi
        echo "[FrameWarp] Ad-hoc signing $CP_BIN with dyld/modding entitlements (SIP stays enabled)..."
        codesign --force --sign - --entitlements "$local_ent" "$CP_BIN"
        codesign --force --sign - "$PROBE_LIB" "$WARP_LIB" 2>/dev/null || true
        check_entitlements
        exit 0
        ;;

    restore-sign)
        if [[ -f "${CP_BIN}.orig_backup" ]]; then
            echo "[FrameWarp] Restoring original CDPR binary from ${CP_BIN}.orig_backup..."
            cp -p "${CP_BIN}.orig_backup" "$CP_BIN"
            check_entitlements
        else
            echo "[FrameWarp] No backup found at ${CP_BIN}.orig_backup (binary is already unmodified)."
        fi
        exit 0
        ;;

    probe)
        [[ -f "$PROBE_LIB" ]] || (cd "$ROOT_DIR" && make probe)
        echo "[FrameWarp] Launching Cyberpunk 2077 with Phase 0 Diagnostic Probe..."
        echo "            Log will be written to: $ROOT_DIR/probe.log"
        export SteamAppId=1091500
        export SteamGameId=1091500
        export FRAMEWARP_PROBE_LOG="$ROOT_DIR/probe.log"
        export DYLD_INSERT_LIBRARIES="$PROBE_LIB"
        exec "$CP_BIN" "${GAME_ARGS[@]}"
        ;;

    run)
        [[ -f "$WARP_LIB" ]] || (cd "$ROOT_DIR" && make dylib)
        echo "[FrameWarp] Launching Cyberpunk 2077 with macOS Reflex 2 Frame Warp..."
        echo "            Hotkeys: F9 = Settings Menu | F10 = Toggle Warp | F8 = 90 FPS Burst Snap | Opt+Up/Dn = Draw Ahead"
        export SteamAppId=1091500
        export SteamGameId=1091500
        export FRAMEWARP_OFFSETS_JSON="$ROOT_DIR/cp2077_arm64_offsets.json"
        export DYLD_INSERT_LIBRARIES="$WARP_LIB"
        exec "$CP_BIN" "${GAME_ARGS[@]}"
        ;;
esac
