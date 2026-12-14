#pragma once
// Phase 2 & 3: Objective-C MetalFX / MTLCommandBuffer / CAMetalLayer Hook Engine
// for injectable `libMetalFrameWarp.dylib`.

#include "core/config.h"
#include "core/input_hid.h"
#include "dylib/cp2077_arm64.h"
#include <string>

namespace fw {

struct HookRuntimeStatus {
    bool        metalfx_interpolator_seen = false;
    bool        metalfx_scaler_seen       = false;
    bool        native_matrices_seen      = false;
    bool        separate_ui_seen          = false;
    bool        warp_engine_ready         = false;
    bool        mouse_is_turning          = false;
    uint64_t    presents_seen             = 0;
    uint64_t    fi_calls_seen             = 0;
    double      calib_rad_per_count_x     = 0.0;
    double      calib_rad_per_count_y     = 0.0;
    std::string active_path               = "waiting for MetalFX / Present";
};

// Installs Objective-C method swizzles on MetalFX descriptors, CAMetalLayer, and MTLCommandBuffer.
void install_metal_hooks(Config* cfg, Telemetry* telemetry, RawInputCapture* input, CyberpunkARM64Hooks* cp_hooks);

// Returns a thread-safe snapshot of live hook diagnostics for the HUD overlay.
HookRuntimeStatus get_hook_runtime_status();

// Allows manual sensitivity scale adjustment (multiplies auto/default radians per mouse count).
void set_manual_sensitivity_scale(double scale);
double get_manual_sensitivity_scale();

// Returns true if the game currently has the cursor hidden (active 3D gameplay vs pause/menu).
bool is_cursor_hidden();

// Triggers an asynchronous 16-frame 90 FPS GPU side-by-side (PRE-WARP | POST-WARP) burst capture
// into test_results/snaps/<label or timestamp>/ (zero stutter: GPU downsamples into shared UMA ring,
// background thread encodes PNGs + burst_metrics.csv and writes /tmp/fw_last_burst.txt on completion).
void trigger_frame_burst(const char* label = nullptr);

// Enable or pause automatic fast-swipe burst captures (used by fw_autotest to avoid collisions).
void set_auto_burst_enabled(bool enabled);

} // namespace fw
