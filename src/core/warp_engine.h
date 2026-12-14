#pragma once
// Clean-Room Metal Frame Warp Engine (macOS Apple Silicon replacement for nvngx_latewarp.dll).
// Encodes depth-aware Z-buffered reprojection, disocclusion inpainting, edge blur,
// viewmodel near-depth exclusion, and HUD preservation into a Metal command buffer.

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include "core/camera_math.h"
#include "core/config.h"
#include <cstdint>
#include <string>

namespace fw {

enum class HudMode : uint32_t {
    None             = 0,  // No HUD compositing (scene already has no HUD or handled externally)
    SeparateStraight = 1,  // Separate RGBA UI texture (straight alpha, e.g. MetalFX uiTexture)
    SeparatePremul   = 2,  // Separate RGBA UI texture (premultiplied alpha)
    CompositedCover  = 3,  // Backbuffer (with HUD) + Hudless scene -> cover extracted & composited last
    SeparateUiMask   = 4,  // Backbuffer (with HDR HUD) + separate transparent UI mask (RGBA8_sRGB) -> 100% HDR-exact!
};

#ifdef __OBJC__
struct WarpRequest {
    id<MTLTexture> colour        = nil;  // HUD-less scene color (required)
    id<MTLTexture> depth         = nil;  // Scene depth texture (required)
    id<MTLTexture> output        = nil;  // Destination warped texture (required, ShaderWrite)
    id<MTLTexture> prev_colour   = nil;  // Optional: previous frame HUD-less color for temporal inpainting
    id<MTLTexture> ui_or_backbuf = nil;  // Optional: separate UI texture OR backbuffer-with-HUD (per hud_mode)
    id<MTLTexture> precomputed_cover = nil; // Optional: precomputed HUD cover alpha texture

    // Either provide `matrix_buffer` (from LateLatchGate) OR direct `matrices` (engine uploads immediately)
    id<MTLBuffer>   matrix_buffer = nil;
    WarpMatricesGPU matrices{};

    HudMode hud_mode         = HudMode::None;
    float   hud_pq_scale     = 0.0f;     // 0 = direct SDR hudless; >0 = Rec.709 -> Rec.2020 ST.2084 PQ (nits / 10000)
    bool    depth_inverted   = true;     // Cyberpunk 2077 & MetalWarpLab use Reversed-Z (near=1, far=0)
    float   near_plane       = 0.05f;
    float   viewmodel_metres = 0.75f;    // Near-depth exclusion threshold (0 = disabled)
    bool    pure_rotation    = false;    // Fast-path when camera did not translate
    float   edge_blur        = 0.0f;     // Optional edge smear strength (0 = off)
    bool    debug_black      = false;    // Advanced: draw black wherever nothing warped
};
#endif

class MetalWarpEngine {
public:
    MetalWarpEngine();
    ~MetalWarpEngine();

#ifdef __OBJC__
    bool init(id<MTLDevice> device);
    void shutdown();

    // Encodes the full Frame Warp pipeline into `cmdBuf`.
    bool encode(id<MTLCommandBuffer> cmdBuf, const WarpRequest& req);

    // Draws a crisp zero-window GPU telemetry strip directly onto `target` (0.01ms, zero NSWindow!).
    void encode_osd(id<MTLCommandBuffer> cmdBuf, id<MTLTexture> target, const char* ascii_text);

    // Captures a lightweight side-by-side (PRE-WARP | POST-WARP) SDR-tonemapped diagnostic snapshot (~0.08ms!).
    void encode_snap_sidebyside(id<MTLCommandBuffer> cmdBuf,
                                id<MTLTexture> pre_tex,
                                id<MTLTexture> post_tex,
                                id<MTLTexture> out_rgba8,
                                bool is_hdr);

    // 3-microsecond GPU check: measures mean relative diff between MetalFX interp & real frames
    // to detect when Apple MetalFX optical flow aborts and duplicates real(N) on fast pans!
    void encode_detect_fi_dup(id<MTLCommandBuffer> cmdBuf,
                              id<MTLTexture> interp_tex,
                              id<MTLTexture> real_tex,
                              id<MTLBuffer> out_float_buf);
#endif

    bool ready() const { return ready_; }
    const std::string& status() const { return status_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool  ready_ = false;
    std::string status_ = "uninitialized";
};

} // namespace fw
