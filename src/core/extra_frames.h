#pragma once
// Extra Frames Engine (macOS equivalent of chasmlol's borderless overlay swapchain).
// Creates a click-through child/borderless NSWindow backed by a dedicated CAMetalLayer
// and a dedicated MTLCommandQueue, continuously re-warping the newest finished game frame
// at up to display refresh rate (120Hz ProMotion / 240Hz+ external) with the latest mouse aim.

#ifdef __OBJC__
#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#endif

#include "core/camera_math.h"
#include "core/config.h"
#include "core/warp_engine.h"
#include <functional>

namespace fw {

#ifdef __OBJC__
struct ExtraFrameSnapshot {
    id<MTLTexture>   colour         = nil;   // Private copy of newest completed HUD-less frame
    id<MTLTexture>   depth          = nil;   // Private copy of newest completed depth buffer
    id<MTLTexture>   prev_colour    = nil;   // Optional previous HUD-less frame
    id<MTLTexture>   ui_or_backbuf  = nil;   // Optional UI or backbuffer-with-HUD
    HudMode          hud_mode       = HudMode::None;
    float            hud_pq_scale   = 0.0f;
    bool             depth_inverted = true;
    float            near_plane     = 0.05f;
    simd::float4x4   rendered_w2v   = matrix_identity_float4x4;
    simd::float4x4   rendered_v2c   = matrix_identity_float4x4;
    simd::float4x4   prev_w2v       = matrix_identity_float4x4;
    simd::float4x4   prev_v2c       = matrix_identity_float4x4;
    bool             has_prev       = false;
    uint64_t         epoch          = 0;
    uint64_t         captured_us    = 0;
    double           ref_mx         = 0.0;
    double           ref_my         = 0.0;
    double           lead_yaw       = 0.0;
    double           lead_pitch     = 0.0;
};

// Callback invoked by the Extra Frames thread right before each extra warp to get the
// latest target camera matrices (or pure-rotation deltas) for the snapshot.
using ExtraAimCallback = std::function<void(
    const ExtraFrameSnapshot& snap,
    simd::float4x4&           out_target_w2v,
    simd::float4x4&           out_target_v2c,
    bool&                     out_pure_rotation)>;
#endif

class ExtraFramesOverlay {
public:
    ExtraFramesOverlay();
    ~ExtraFramesOverlay();

#ifdef __OBJC__
    bool init(id<MTLDevice> device, NSWindow* host_window, Config* cfg, Telemetry* telemetry,
              CAMetalLayer* game_layer = nil);
    void shutdown();

    // Publishes a new completed frame snapshot from the game's render/present path.
    void publish_frame(const ExtraFrameSnapshot& snap);

    // Sets the callback that supplies the live mouse-aimed target matrices on each extra frame.
    void set_aim_callback(ExtraAimCallback cb);

    // Synchronizes overlay visibility and frame geometry with the host window (call on main thread or safe).
    void sync_with_host_window(bool visible);
#endif

    bool active() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fw
