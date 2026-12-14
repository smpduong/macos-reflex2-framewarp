# macOS Reflex 2 Frame Warp (Apple Silicon / Metal)

A native, clean-room **Metal + Apple Silicon** implementation of **Reflex 2–style Frame Warp** (late-latched camera reprojection, **Draw Ahead**, **Gun Held Still**, **MetalFX 2× Frame Interpolation pairing**, and **Extra Frames** overlay), inspired by [chasmlol/reflex2-framewarp-reshade](https://github.com/chasmlol/reflex2-framewarp-reshade) and built for the native macOS **Cyberpunk 2077** build and standalone testing via **MetalWarpLab**.

> **Single-player only.** Hooks MetalFX / `CAMetalLayer` / `MTLCommandBuffer` (Phases 0–3, zero re-signing, SIP stays ON) and optionally hooks Cyberpunk 2077's ARM64 camera functions for Phase 4 Draw Ahead (`--prepare-sign`, SIP still stays ON). Never use in online/anti-cheat games.

---

## Highlights & Benchmarks (Apple M5 Max)

| Component | Implementation | Measured Cost (M5 Max) |
|---|---|---|
| **GPU Frame Warp Compute** | Clean-room Metal 3.2 (`shaders/framewarp.metal`): pure-rotation exact homography (`P·R⁻¹·P⁻¹`), 64-bit `atomic_max` Z-buffered 3D splat, 8-ray background-biased disocclusion inpainting, directional edge blend, and zero-window GPU bitmap-font OSD | **0.48 ms** (1440p) / **1.04 ms** (4K HDR) pure rotation<br>**0.75 ms** (1440p) / **1.80 ms** (4K) full 3D Z-splat |
| **4K HDR10 HUD Pinning (`HUD:UI`)** | Captures Cyberpunk 2077's dedicated full-res `RGBA8Unorm_sRGB` transparent UI render target (`load=Clear`, `depth=nil`), erases HUD elements from the warp source (2 px halo dilation + 280 px minimap inpaint), and pins HDR10 PQ HUD unwarped | 100% HDR10-exact (`0.0` false positives on 3D world; zero world or HUD ghosting) |
| **Apple Silicon UMA Late-Latching** | `MTLSharedEvent` GPU arrival gate + `QOS_CLASS_USER_INTERACTIVE` CPU matrix write into coherent `MTLStorageModeShared` 8-slot ring buffer + 250 ms deadlock watchdog | **~360 µs** wakeup latency, 0 timeouts |
| **1000 Hz Mouse Input** | Dual-stream lock-free 16384-entry ring buffer: listen-only `CGEventTap` (`kCGMouseEventDeltaX/Y`, matches Cyberpunk's `NSEvent.deltaX` macOS pointer acceleration 1:1) + `IOHIDManager` raw mouse/keyboard hotkeys + `GameController` right-stick | Zero speed-dependent sensitivity drift (`R² ≈ 0.99–1.00`) |
| **Low-Latency Swapchain** | Caps `CAMetalLayer.maximumDrawableCount` from `3 → 2` | Cuts ~15–20 ms of 4K swapchain queue latency |
| **MetalFX 2× FG Pairing** | Exact FIFO pairing of `MTLFXFrameInterpolator` `[interp, real]` encodes to `presentDrawable:` + live `worldToViewMatrix` / `viewToClipMatrix` capture | Smooth 120 Hz pacing on both real & interpolated frames |
| **Phase 4 ARM64 Draw Ahead & Gun Held Still** | Triple fail-closed ARM64 detours (UUID + 16-byte prologue verification + PC-relative instruction guard) for Cyberpunk 2077 macOS (`UUID 2646BB61-7EAA-38DA-953B-95DEBEFAD5C4`): `look_turn` (`0x2829FCC`, `X8` sret ABI), `set_frame_camera` (`0x522DBC0`), `plane_cameras` (`0x43E1414`), `camera_update` (`0x522ADD4`) | Cuts uncovered edge shift by ~65–70% with 0 ms added delay & stabilizes weapon plane |

---

## Build & Verification

Requires Xcode Command Line Tools on Apple Silicon (`arm64`, macOS 15+). Shaders are embedded and compiled natively via Metal at runtime (no offline `MetalToolchain` required).

```bash
# Build MetalWarpLab, test_warp_math, libMetalFrameWarpProbe.dylib, and libMetalFrameWarp.dylib
make all

# Run the automated 17-check Apple Silicon GPU + Math + ARM64 ABI test suite
./scripts/run_test_bundle.sh offline
```

---

## Quick Start

### 1. Standalone Interactive Testbed (`MetalWarpLab`)
Experience Frame Warp, UMA Late-Latching, Extra Frames (240+ FPS), Freeze Frame, Zoom Out, and Black Disocclusions immediately without launching a game:

```bash
./build/MetalWarpLab
```

### 2. Cyberpunk 2077 (Steam macOS, SIP ON)
CDPR's official macOS Steam binary already carries `allow-dyld-environment-variables` and `disable-library-validation`, so **Phases 0–3 work out of the box with zero re-signing**:

```bash
# Inspect binary, UUID, and entitlements
./scripts/launch_cp2077.sh --check

# Launch Cyberpunk 2077 with macOS Reflex 2 Frame Warp
./scripts/launch_cp2077.sh
```

> Grant **Input Monitoring** permission to your terminal app (`System Settings → Privacy & Security → Input Monitoring`) so `CGEventTap` + `IOHIDManager` can capture 1000 Hz mouse deltas and raw hotkeys inside fullscreen games.
>
> **Tip for native macOS `Cmd+Tab` / Spaces switching:** Launching directly via Steam Launch Options (`DYLD_INSERT_LIBRARIES="/path/to/build/libMetalFrameWarp.dylib" %command%`) uses native LaunchServices fullscreen focus rather than Terminal `exec`.

### 3. Optional Phase 4: ARM64 Draw Ahead + Gun Held Still
To enable native ARM64 `look_turn`, `set_frame_camera` Draw Ahead, and `plane_cameras` Gun Held Still (requires `allow-jit` for `MAP_JIT` trampolines; **SIP remains ON** and original binary is backed up automatically):

```bash
# One-time ad-hoc re-sign (backs up original to Cyberpunk2077.orig_backup)
./scripts/launch_cp2077.sh --prepare-sign

# Launch with Phase 4 Draw Ahead active
./scripts/run_test_bundle.sh phase4-ahead

# Restore original CDPR-signed binary anytime
./scripts/launch_cp2077.sh --restore-sign
```

---

## Diagnostic Test Bundles

Use `./scripts/run_test_bundle.sh <bundle>` to run isolated profiles with per-bundle logs written to `test_results/`:

| Bundle | Command | Purpose |
|---|---|---|
| **Offline Suite** | `./scripts/run_test_bundle.sh offline` | 17 automated GPU reprojection, HUD, viewmodel, GPU OSD, `CGEventTap`, quaternion, and ARM64 prologue checks + M5 Max benchmarks |
| **1. Baseline** | `./scripts/run_test_bundle.sh baseline` | Pure Frame Warp (`HUD:UI` HDR10 pinning, `2 Drawables`, `CGEvent Accel`, `0 ms` delay, crisp `0.0` edge blur) |
| **2. Low Border** | `./scripts/run_test_bundle.sh low-border` | Baseline + `Input Delay = 15 ms` (halves fast-flick edge shift without re-signing) |
| **3. HDR Probe** | `./scripts/run_test_bundle.sh hdr-probe` | Baseline + `HUD:UI` + one-shot HDR pixel diagnostics |
| **4. Extra 240** | `./scripts/run_test_bundle.sh extra-240` | Click-through 240 FPS HDR10-matched overlay between base game frames |
| **5. Phase 4 Draw Ahead** | `./scripts/run_test_bundle.sh phase4-ahead` | Full ARM64 `look_turn` + zero-bounce `set_frame_camera` Draw Ahead (`0.40`) + `plane_cameras` Gun Held Still + `HUD:UI` |

---

## In-Game Hotkeys

Raw `IOHIDManager` hotkeys work even when Cyberpunk captures fullscreen input:

| Hotkey | Action |
|---|---|
| **`F9`** or **`Ctrl + Option + M`** | Toggle Settings Menu Panel (unlocks mouse cursor automatically) |
| **`F10`** or **`Ctrl + Option + W`** | Toggle Frame Warp ON / OFF |
| **`Ctrl + Option + F`** | Toggle **Freeze Frame** (snapshots 1 frame; look around freely inside it) |
| **`Ctrl + Option + B`** | Toggle **Black Disocclusion Debug** |
| **`Ctrl + Option + E`** | Cycle **Extra Frames** (`OFF` / `120` / `240` FPS) |
| **`Ctrl + Option + H`** | Toggle **Pin HUD** (SDR only — under macOS HDR, Cyberpunk applies final tonemapping after MetalFX) |
| **`Ctrl + Option + [` / `]`** | Adjust **Zoom Out** (`0°–70°`) |
| **`Ctrl + Option + Up` / `Down`** | Adjust **Draw Ahead** (`±0.10`) |

---

## Project Layout

```
├── Makefile                        # Zero-dependency Apple Clang arm64 build
├── cp2077_arm64_offsets.json       # Verified ARM64 RVAs & 16-byte prologue guards
├── shaders/
│   ├── framewarp.metal             # Clean-room Metal 3.2 Frame Warp compute kernels
│   └── lab_scene.metal             # MetalWarpLab 3D test scene & HUD shaders
├── src/
│   ├── core/                       # camera_math, config, input_hid (CGEventTap+IOHID), late_latch, warp_engine, extra_frames
│   ├── dylib/                      # dylib_entry (HUD/hotkeys), metal_hooks (MetalFX/CAMetalLayer), cp2077_arm64 (Phase 4)
│   ├── lab/main.mm                 # Standalone MetalWarpLab app
│   └── probe/probe_entry.mm        # Phase 0 read-only MetalFX diagnostic probe
├── scripts/
│   ├── embed_shaders.py            # Generates build/embedded_shaders.h
│   ├── scan_cp2077_arm64.py        # Offline Mach-O ARM64 offset scanner
│   ├── launch_cp2077.sh            # Steam Cyberpunk 2077 launcher & --prepare-sign / --restore-sign
│   └── run_test_bundle.sh          # Isolated diagnostic test bundles
└── tests/test_warp_math.mm         # Automated GPU + Math + ARM64 ABI verification & benchmarks
```
