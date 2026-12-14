#pragma once
// Shared runtime settings & live telemetry for macOS Reflex 2 Frame Warp.

#include <atomic>
#include <cstdint>
#include <mach/mach_time.h>

namespace fw {

inline uint64_t now_us() {
    static mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    uint64_t ticks = mach_absolute_time();
    // Avoid overflow: split into quotient & remainder when needed
    __uint128_t ns = (static_cast<__uint128_t>(ticks) * tb.numer) / tb.denom;
    return static_cast<uint64_t>(ns / 1000ULL);
}

struct Config {
    std::atomic<bool>  enabled{true};               // F10 / Ctrl+Opt+W toggle
    std::atomic<bool>  movement_warp{false};        // Follow 1st-person camera translation
    std::atomic<bool>  controller_enabled{true};    // Right-stick turn prediction
    std::atomic<bool>  fg_warp_enabled{true};       // Pair Frame Warp with MetalFX Frame Interpolation
    std::atomic<bool>  hud_preserve{true};          // Ctrl+Opt+H: HUDless isolation + smoothstep cover gate (fixes dragging & HUD ghosting!)
    std::atomic<bool>  low_latency_queue{true};     // Cap CAMetalLayer to 2 drawables (~15-20ms lower latency)
    std::atomic<bool>  match_macos_accel{true};     // Use 1000Hz CGEventTap accelerated deltas (matches Cyberpunk NSEvent.deltaX!)
    std::atomic<int>   extra_fps{0};                // Extra Frames target FPS (0 = off, 120/240/etc.)
    std::atomic<int>   input_delay_ms{0};           // 0..50 ms: aim warp slightly in past for smaller edge strips
    std::atomic<float> draw_ahead{0.55f};           // 0.0..2.0 (PageUp/PageDown +/- 0.10; 0.55 default matches chasmlol)
    std::atomic<float> edge_blur{0.35f};            // 0.0..2.0 subtle directional edge blend (never blurs valid interior)
    std::atomic<float> viewmodel_metres{0.0f};      // Near-depth exclusion threshold (0 = off; raise in F9/Ctrl+Opt+M menu if synced)
    std::atomic<bool>  gun_held_still{true};        // Stabilize weapon plane under Draw Ahead
    std::atomic<bool>  late_latch_enabled{true};    // MTLSharedEvent GPU gate + UMA matrix update

    // Advanced / Diagnostic modes (from chasmlol / reflex2-warp-lab)
    std::atomic<bool>  freeze_frame{false};         // Freeze one frame and look around inside it
    std::atomic<float> zoom_out_deg{0.0f};          // 0..70 degrees wider target FOV
    std::atomic<bool>  debug_black_holes{false};    // Render disocclusions & edges pure black
    std::atomic<bool>  show_osd{true};              // FPS & latency counter
    std::atomic<bool>  big_osd{false};              // Large top-left telemetry box
};

struct Telemetry {
    std::atomic<float>    base_fps{0.0f};
    std::atomic<float>    shown_fps{0.0f};
    std::atomic<float>    game_latency_ms{0.0f};    // Mouse-to-frame-done without warp
    std::atomic<float>    warp_latency_ms{0.0f};    // Mouse-to-warp-done with late-latch
    std::atomic<float>    gpu_warp_ms{0.0f};        // Pure GPU compute time of MetalWarpEngine
    std::atomic<float>    last_warp_deg{0.0f};      // Magnitude of last warp angle (degrees)
    std::atomic<uint64_t> frames_warped{0};
    std::atomic<uint64_t> extra_frames_shown{0};
    std::atomic<uint64_t> late_latch_waits{0};
    std::atomic<uint64_t> late_latch_timeouts{0};
    std::atomic<double>   late_latch_avg_us{0.0};
};

} // namespace fw
