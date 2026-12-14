#pragma once
// Phase 4: Cyberpunk 2077 Native ARM64 Hook Engine (Draw Ahead, Look Code, Gun Held Still).
// Triple fail-closed design:
//   1. Verifies exact Mach-O UUID matches `cp2077_arm64_offsets.json`
//   2. Verifies exact 16-byte ARM64 function prologue matches disassembly
//   3. Verifies zero PC-relative instructions exist in the relocated 16-byte prologue
// When offsets are absent, UUID mismatches, or binary lacks allow-jit (--prepare-sign not run),
// gracefully falls back to MetalFX-only Frame Warp with zero crashes!

#include "core/camera_math.h"
#include "core/config.h"
#include "core/input_hid.h"
#include <cstdint>
#include <string>

namespace fw {

// Exposed for offline unit tests
bool is_arm64_pc_relative_insn(uint32_t insn);

struct LookTelemetry {
    bool     look_hooked       = false;
    bool     camera_hooked     = false;
    bool     planes_hooked     = false;
    bool     mouse_turns_view  = false;
    double   rad_per_count_x   = 0.0;
    double   rad_per_count_y   = 0.0;
    double   zoom              = 1.0;
    double   stick_speed_yaw   = 0.0;
    double   stick_speed_pitch = 0.0;
    uint64_t last_look_us      = 0;
    uint64_t look_calls        = 0;
    uint64_t cam_calls         = 0;
    uint64_t gun_held_count    = 0;
    double   cum_said_x        = 0.0;
    double   cum_said_y        = 0.0;
    double   cum_yaw_deg       = 0.0;
    double   cum_pitch_deg     = 0.0;
};

struct DrawAheadState {
    double   lead_yaw   = 0.0;
    double   lead_pitch = 0.0;
    double   read_mx    = 0.0;
    double   read_my    = 0.0;
    uint64_t handed_us  = 0;
    uint64_t seq        = 0;
    Axes     drawn_axes{};
    Axes     own_axes{};
    bool     valid      = false;
    views::Pose pose{};
};

class CyberpunkARM64Hooks {
public:
    bool init(Config* cfg, RawInputCapture* input, const char* offsets_json_path = nullptr);
    void shutdown();

    bool look_hooked() const;
    bool camera_hooked() const;
    bool planes_hooked() const;
    std::string binary_uuid() const;

    LookTelemetry  latest_look() const;
    DrawAheadState latest_draw_ahead() const;

    // Matches a MetalFX WorldToView matrix against the 16-entry Draw Ahead ring buffer
    // so Frame Warp subtracts the EXACT lead baked into that specific frame!
    bool match_handed_by_w2v(const simd::float4x4& w2v, DrawAheadState& out) const;

    // Updates the measured hand-over-to-warp latency (microseconds) so Draw Ahead predicts accurately.
    void update_reach_us(uint64_t reach_us);

    // Feeds MetalFX-calibrated sensitivity as fallback if look_turn hasn't seen mouse movement yet.
    void set_fallback_calibration(double rpc_x, double rpc_y);

    // Injects synthetic mouse counts directly into Cyberpunk's look_turn return value (used by fw_autotest
    // for zero-permission, 100% repeatable standardized camera sweeps!).
    void inject_synthetic_look(double dx, double dy);

    struct Impl;
private:
    Impl* impl_ = nullptr;
};

} // namespace fw
