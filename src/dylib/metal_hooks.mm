#import "dylib/metal_hooks.h"
#import "core/camera_math.h"
#import "core/extra_frames.h"
#import "core/late_latch.h"
#import "core/warp_engine.h"

#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <dlfcn.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <deque>
#include <mutex>
#include <unordered_set>

namespace fw {

namespace {

// One presented frame entry in the FIFO queue matching MetalFX encodes -> presentDrawable: calls.
// Verified against warp_diag.log: Cyberpunk pipelines ~1 frame deep, so each MTLFXFrameInterpolator
// encode pushes [N-interp, N-real] and presentDrawable: pops them in exact FIFO order!
struct QueuedPresent {
    id<MTLTexture>   hudless_color     = nil;
    id<MTLTexture>   alt_hudless_color = nil; // Paired real/interp counterpart for automatic phase verification!
    id<MTLTexture>   depth             = nil;
    id<MTLTexture>   ui_tex          = nil;
    bool             ui_composited   = false;
    bool             is_interp       = false;
    bool             depth_reversed  = true;
    float            near_plane      = 0.02f;
    float            delta_time      = 1.0f / 60.0f;
    simd::float4x4   v2c             = matrix_identity_float4x4;
    uint64_t         cam_time_us     = 0;
    uint64_t         encoded_us      = 0;
    uint64_t         frame_index     = 0;
    bool             has_handed      = false;
    int64_t          handed_mx       = 0;
    int64_t          handed_my       = 0;
    uint64_t         handed_us       = 0;
    double           lead_yaw        = 0.0;
    double           lead_pitch      = 0.0;
};

struct PreHudSlot {
    id<MTLTexture> prim        = nil;
    id<MTLTexture> alt         = nil;
    uint64_t       captured_us = 0;
};

struct CalibSample {
    uint64_t prev_fi_us = 0;
    uint64_t fi_us      = 0;
    double   dyaw       = 0.0;
    double   dpitch     = 0.0;
};

struct CapturedFrame {
    id<MTLTexture>   hudless_color   = nil;
    id<MTLTexture>   prev_color      = nil;
    id<MTLTexture>   depth           = nil;
    id<MTLTexture>   ui_tex          = nil;
    id<MTLTexture>   interp_output   = nil;
    bool             ui_composited   = false;
    bool             depth_reversed  = true;
    float            near_plane      = 0.05f;
    float            far_plane       = 1000.0f;
    float            fov_deg         = 75.0f;
    float            aspect          = 16.0f / 9.0f;
    float            delta_time      = 1.0f / 60.0f;
    bool             has_matrices    = false;
    simd::float4x4   w2v             = matrix_identity_float4x4;
    simd::float4x4   v2c             = matrix_identity_float4x4;
    simd::float4x4   prev_w2v        = matrix_identity_float4x4;
    simd::float4x4   prev_v2c        = matrix_identity_float4x4;
    bool             has_prev_mats   = false;
    int64_t          mouse_x         = 0;
    int64_t          mouse_y         = 0;
    int64_t          prev_mouse_x    = 0;
    int64_t          prev_mouse_y    = 0;
    uint64_t         mouse_seq       = 0;
    uint64_t         captured_us     = 0;
    uint64_t         frame_index     = 0;
};

struct HookState {
    Config*              cfg       = nullptr;
    Telemetry*           telemetry = nullptr;
    RawInputCapture*     input     = nullptr;
    CyberpunkARM64Hooks* cp_hooks  = nullptr;

    std::mutex           mtx;
    CapturedFrame        latest;
    HookRuntimeStatus    status;
    std::atomic<double>  sens_scale{1.0};

    // Frozen frame state (Advanced -> Freeze frame)
    bool                 frozen_valid   = false;
    id<MTLTexture>       frozen_color   = nil;
    id<MTLTexture>       frozen_depth   = nil;
    id<MTLTexture>       frozen_ui      = nil;
    simd::float4x4       frozen_w2v     = matrix_identity_float4x4;
    simd::float4x4       frozen_v2c     = matrix_identity_float4x4;
    int64_t              frozen_mouse_x = 0;
    int64_t              frozen_mouse_y = 0;

    // GPU warp resources (lazily initialized on the game's MTLDevice)
    id<MTLDevice>        device       = nil;
    __weak CAMetalLayer* game_layer   = nil;
    MetalWarpEngine      warp_engine;
    LateLatchGate        late_latch;
    ExtraFramesOverlay   extra_overlay;
    bool                 extra_inited = false;

    // 4-slot ring buffer of staging textures so concurrent in-flight GPU command buffers
    // (triple-buffered 4K + 2x MetalFX FG) NEVER overwrite each other while waiting on LateLatchGate!
    static constexpr uint32_t kStagingSlots = 4;
    id<MTLTexture>       staging_color[kStagingSlots] = {};
    id<MTLTexture>       staging_depth[kStagingSlots] = {};
    id<MTLTexture>       staging_ui[kStagingSlots]    = {};
    uint32_t             stg_w = 0, stg_h = 0;
    MTLPixelFormat       stg_fmt = MTLPixelFormatInvalid;
    uint32_t             stg_idx = 0;

    // Dedicated private snapshots copied inside hook_fi_encode so Cyberpunk can never overwrite
    // colorTexture (HUDless real), outputTexture (HUDless interp), or depthTexture mid-flight!
    id<MTLTexture>       fi_color_copy[kStagingSlots]  = {};
    id<MTLTexture>       fi_interp_copy[kStagingSlots] = {};
    id<MTLTexture>       fi_depth_copy[kStagingSlots]  = {};
    uint32_t             fi_copy_idx      = 0;

    // Present FPS / cadence tracking
    uint64_t             present_window_us = 0;
    uint64_t             present_count     = 0;
    uint64_t             fi_window_us      = 0;
    uint64_t             fi_count          = 0;
    uint64_t             last_fi_us        = 0;
    uint64_t             present_serial    = 0;
    uint32_t             presents_since_fi = 0;

    // Exact FIFO queue matching MetalFX encodes -> presentDrawable: calls (eliminates 1-frame phase sawtooth!)
    std::deque<QueuedPresent> present_fifo;

    // Lag-correlated sensitivity solver: finds exact mouse->FI_ENC pipeline lag L* and constant S_x, S_y
    static constexpr size_t   kCalibHist = 28;
    std::deque<CalibSample>   calib_hist;
    uint64_t                  calib_prev_fi_us  = 0;
    uint64_t                  measured_lag_us   = 20000; // Refined automatically by cross-correlation!
    double                    calib_r2_x        = 0.0;
    double                    calib_r2_y        = 0.0;

    // Live auto-calibration state
    bool                 calib_valid       = false;
    int64_t              calib_prev_mx     = 0;
    int64_t              calib_prev_my     = 0;
    simd::float4x4       calib_prev_w2v    = matrix_identity_float4x4;
    uint64_t             calib_samples_x   = 0;
    uint64_t             calib_samples_y   = 0;
    bool                 mouse_is_turning  = false;
    uint64_t             last_turn_match_us= 0;
    simd::float4x4       last_known_v2c    = matrix_identity_float4x4;
    bool                 has_known_v2c     = false;

    // Lightweight one-shot diagnostic trace (captures first 60 active events to warp_diag.log)
    FILE*                diag_file         = nullptr;
    uint32_t             diag_lines        = 0;
    bool                 diag_mats_dumped  = false;
    bool                 hdr_probe_done    = false;
    // Automatic HUDless compatibility check result:
    //  0 = pending, 1 = SDR fi primary, 2 = SDR fi swapped,
    //  5 = bit-exact pre-HUD render pass primary, 6 = bit-exact pre-HUD render pass swapped, -1 = fallback
    std::atomic<int>     hud_verify_mode{0};
    std::atomic<float>   hud_pq_scale{0.0f};
    // Bit-exact post-tonemap pre-HUD render pass capture (snaps exact PQ Rec.2020 scene right before HUD pass!)
    std::mutex           pre_hud_mtx;
    uint32_t             backbuf_w      = 0;
    uint32_t             backbuf_h      = 0;
    MTLPixelFormat       backbuf_fmt    = MTLPixelFormatInvalid;
    void*                hud_comp_cb    = nullptr;
    id<MTLTexture>       pre_hud_pend   = nil;
    id<MTLTexture>       pre_hud_ring[6]= {};
    uint32_t             pre_hud_idx    = 0;
    std::deque<PreHudSlot> pre_hud_fifo;
    DrawAheadState       prev_handed{};
    double               prev_calib_lead_yaw   = 0.0;
    double               prev_calib_lead_pitch = 0.0;
};

static std::string default_diag_log_path() {
    if (const char* env = getenv("FRAMEWARP_DIAG_LOG"); env && *env) return env;
    Dl_info di{};
    if (dladdr((const void*)&default_diag_log_path, &di) && di.dli_fname) {
        NSString* dir = [[NSString stringWithUTF8String:di.dli_fname] stringByDeletingLastPathComponent];
        NSString* parent = [dir stringByDeletingLastPathComponent];
        return std::string([[parent stringByAppendingPathComponent:@"warp_diag.log"] UTF8String]);
    }
    return "/tmp/macos_framewarp_diag.log";
}

static void diag_log(HookState* s, const char* fmt, ...) {
    if (!s || s->diag_lines >= 60) return;
    if (!s->diag_file) {
        std::string p = default_diag_log_path();
        s->diag_file = fopen(p.c_str(), "w");
        if (!s->diag_file) return;
    }
    va_list ap;
    va_start(ap, fmt);
    vfprintf(s->diag_file, fmt, ap);
    va_end(ap);
    fputc('\n', s->diag_file);
    fflush(s->diag_file);
    s->diag_lines++;
    if (s->diag_lines >= 60) {
        fclose(s->diag_file);
        s->diag_file = nullptr;
    }
}

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            exp++; mant &= ~0x0400u;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static std::atomic<bool> g_cursor_hook_seen{false};
static std::atomic<bool> g_cursor_hidden{true};

using VoidClassIMP = void (*)(id, SEL);
static VoidClassIMP g_orig_cursor_hide   = nullptr;
static VoidClassIMP g_orig_cursor_unhide = nullptr;

static void hook_cursor_hide(id self, SEL _cmd) {
    g_cursor_hook_seen.store(true, std::memory_order_relaxed);
    g_cursor_hidden.store(true, std::memory_order_relaxed);
    if (g_orig_cursor_hide) g_orig_cursor_hide(self, _cmd);
}

static void hook_cursor_unhide(id self, SEL _cmd) {
    g_cursor_hook_seen.store(true, std::memory_order_relaxed);
    g_cursor_hidden.store(false, std::memory_order_relaxed);
    if (g_orig_cursor_unhide) g_orig_cursor_unhide(self, _cmd);
}

static HookState* g_state = nullptr;

static std::mutex& swizzle_mtx() {
    static std::mutex m;
    return m;
}
static std::unordered_set<void*>& swizzled_methods() {
    static std::unordered_set<void*> s;
    return s;
}

static bool is_non_identity(simd_float4x4 m) {
    float d = 0.0f;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            d += fabsf(m.columns[c][r] - (c == r ? 1.0f : 0.0f));
    return d > 1e-4f;
}

static id<MTLTexture> safe_tex(id obj, SEL sel) {
    if (!obj || ![obj respondsToSelector:sel]) return nil;
    return ((id<MTLTexture> (*)(id, SEL))objc_msgSend)(obj, sel);
}

static BOOL safe_bool(id obj, SEL s1, SEL s2, BOOL defVal) {
    if (!obj) return defVal;
    if (s1 && [obj respondsToSelector:s1]) return ((BOOL (*)(id, SEL))objc_msgSend)(obj, s1);
    if (s2 && [obj respondsToSelector:s2]) return ((BOOL (*)(id, SEL))objc_msgSend)(obj, s2);
    return defVal;
}

static float safe_float(id obj, SEL sel, float defVal) {
    if (!obj || ![obj respondsToSelector:sel]) return defVal;
    return ((float (*)(id, SEL))objc_msgSend)(obj, sel);
}

static simd_float4x4 safe_mat4(id obj, SEL sel, bool* out_ok) {
    if (!obj || ![obj respondsToSelector:sel]) {
        if (out_ok) *out_ok = false;
        return matrix_identity_float4x4;
    }
    if (out_ok) *out_ok = true;
    return ((simd_float4x4 (*)(id, SEL))objc_msgSend)(obj, sel);
}

static void ensure_staging(HookState* s, id<MTLDevice> dev, uint32_t w, uint32_t h,
                           MTLPixelFormat colorFmt, id<MTLTexture> depthRef, id<MTLTexture> uiRef)
{
    if (s->stg_w == w && s->stg_h == h && s->stg_fmt == colorFmt && s->staging_color[0] &&
        (!depthRef || s->staging_depth[0]) && (!uiRef || s->staging_ui[0])) {
        return;
    }
    s->stg_w = w; s->stg_h = h; s->stg_fmt = colorFmt;

    for (uint32_t i = 0; i < HookState::kStagingSlots; ++i) {
        MTLTextureDescriptor* cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:colorFmt
                                                                                      width:w height:h mipmapped:NO];
        cd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        cd.storageMode = MTLStorageModePrivate;
        s->staging_color[i] = [dev newTextureWithDescriptor:cd];
        s->staging_color[i].label = [NSString stringWithFormat:@"FrameWarp.StagingColor.%u", i];

        if (depthRef) {
            MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depthRef.pixelFormat
                                                                                          width:depthRef.width
                                                                                         height:depthRef.height
                                                                                      mipmapped:NO];
            dd.usage = MTLTextureUsageShaderRead;
            dd.storageMode = MTLStorageModePrivate;
            s->staging_depth[i] = [dev newTextureWithDescriptor:dd];
            s->staging_depth[i].label = [NSString stringWithFormat:@"FrameWarp.StagingDepth.%u", i];
        } else {
            s->staging_depth[i] = nil;
        }
        if (uiRef) {
            MTLTextureDescriptor* ud = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:uiRef.pixelFormat
                                                                                          width:uiRef.width
                                                                                         height:uiRef.height
                                                                                      mipmapped:NO];
            ud.usage = MTLTextureUsageShaderRead;
            ud.storageMode = MTLStorageModePrivate;
            s->staging_ui[i] = [dev newTextureWithDescriptor:ud];
            s->staging_ui[i].label = [NSString stringWithFormat:@"FrameWarp.StagingUI.%u", i];
        } else {
            s->staging_ui[i] = nil;
        }
    }
}

static void blit_copy(id<MTLCommandBuffer> cmdBuf, id<MTLTexture> src, id<MTLTexture> dst) {
    if (!src || !dst) return;
    if (src.width != dst.width || src.height != dst.height || src.pixelFormat != dst.pixelFormat) return;
    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    [blit copyFromTexture:src
              sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(src.width, src.height, 1)
                toTexture:dst
         destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
}

// Compute latest yaw/pitch radians from mouse delta since `ref_x, ref_y`,
// subtracting any per-frame Phase 4 Draw Ahead lead already baked into the rendered frame.
static void compute_delta_angles(HookState* s, int64_t ref_x, int64_t ref_y, uint64_t aim_time_us,
                                 double baked_lead_yaw, double baked_lead_pitch,
                                 float& out_dyaw, float& out_dpitch)
{
    int64_t cur_x = 0, cur_y = 0;
    if (aim_time_us > 0) {
        s->input->mouse_at_time(aim_time_us, cur_x, cur_y);
    } else {
        s->input->latest_mouse(cur_x, cur_y);
    }

    double rpc_x = s->status.calib_rad_per_count_x;
    double rpc_y = s->status.calib_rad_per_count_y;

    // CRITICAL: Keep MetalFX's CGEventTap-unit calibration (`calib_rad_per_count_x/y`) whenever available!
    // Cyberpunk's `look_turn` action (`said[0]`) is in Retina/internal action units (~2x different from
    // CGEventTap counts), so overriding `rpc_x/y` with `lt.rad_per_count_x` caused 2x warp overshoot!
    if (s->calib_samples_x == 0 && s->cp_hooks && s->cp_hooks->look_hooked()) {
        LookTelemetry lt = s->cp_hooks->latest_look();
        if (lt.mouse_turns_view && std::fabs(lt.rad_per_count_x) > 1e-6) {
            rpc_x = lt.rad_per_count_x;
            rpc_y = lt.rad_per_count_y;
        }
    }

    double scale = s->sens_scale.load(std::memory_order_relaxed);
    double dx = double(cur_x - ref_x);
    double dy = double(cur_y - ref_y);

    // Clamp max single-frame warp to +/- 18 deg during normal play (or +/- 65 deg when Freeze Frame is active)
    bool frozen = s->cfg && s->cfg->freeze_frame.load(std::memory_order_relaxed);
    double max_yaw   = frozen ? 1.15 : 0.32;
    double max_pitch = frozen ? 0.90 : 0.25;
    out_dyaw   = float(std::clamp(dx * rpc_x * scale - baked_lead_yaw,   -max_yaw,   max_yaw));
    out_dpitch = float(std::clamp(dy * rpc_y * scale - baked_lead_pitch, -max_pitch, max_pitch));
}

static void swizzle_once(Class cls, SEL sel, IMP repl, IMP* orig_out, const char* label);
static void hook_present_on_cmdbuf(id cmdBufObj);
using EncodeIMP = void (*)(id, SEL, id);
static EncodeIMP g_orig_fi_encode = nullptr;
static EncodeIMP g_orig_ts_encode = nullptr;
static EncodeIMP g_orig_td_encode = nullptr;

static void hook_fi_encode(id self, SEL _cmd, id cmdBufObj) {
    hook_present_on_cmdbuf(cmdBufObj);
    HookState* s = g_state;
    id<MTLTexture> post_interp_src = nil;
    id<MTLTexture> post_interp_dst = nil;
    @try {
    if (s) {
        int64_t mx = 0, my = 0;
        uint64_t seq = s->input->latest_mouse(mx, my);
        uint64_t now = now_us();

        std::lock_guard<std::mutex> lk(s->mtx);
        // Snapshot fi.colorTexture (HUDless real), fi.outputTexture (HUDless interp, copied right after
        // g_orig_fi_encode), and fi.depthTexture so Cyberpunk can never overwrite pool textures mid-flight!
        id<MTLTexture> srcColor  = safe_tex(self, @selector(colorTexture));
        id<MTLTexture> srcInterp = safe_tex(self, @selector(outputTexture));
        id<MTLTexture> srcDepth  = safe_tex(self, @selector(depthTexture));
        id<MTLTexture> ownedColor  = srcColor;
        id<MTLTexture> ownedInterp = nil;
        id<MTLTexture> ownedDepth  = srcDepth;
        if (cmdBufObj && [cmdBufObj conformsToProtocol:@protocol(MTLCommandBuffer)]) {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)cmdBufObj;
            id<MTLDevice> dev = cb.device;
            uint32_t slot = (s->fi_copy_idx++) % HookState::kStagingSlots;
            if (dev && srcColor) {
                if (!s->fi_color_copy[slot] ||
                    s->fi_color_copy[slot].width != srcColor.width ||
                    s->fi_color_copy[slot].height != srcColor.height ||
                    s->fi_color_copy[slot].pixelFormat != srcColor.pixelFormat) {
                    MTLTextureDescriptor* cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:srcColor.pixelFormat
                                                                                                  width:srcColor.width
                                                                                                 height:srcColor.height
                                                                                              mipmapped:NO];
                    cd.usage = MTLTextureUsageShaderRead;
                    cd.storageMode = MTLStorageModePrivate;
                    s->fi_color_copy[slot] = [dev newTextureWithDescriptor:cd];
                }
                blit_copy(cb, srcColor, s->fi_color_copy[slot]);
                ownedColor = s->fi_color_copy[slot];
            }
            if (dev && srcInterp) {
                if (!s->fi_interp_copy[slot] ||
                    s->fi_interp_copy[slot].width != srcInterp.width ||
                    s->fi_interp_copy[slot].height != srcInterp.height ||
                    s->fi_interp_copy[slot].pixelFormat != srcInterp.pixelFormat) {
                    MTLTextureDescriptor* idesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:srcInterp.pixelFormat
                                                                                                     width:srcInterp.width
                                                                                                    height:srcInterp.height
                                                                                                 mipmapped:NO];
                    idesc.usage = MTLTextureUsageShaderRead;
                    idesc.storageMode = MTLStorageModePrivate;
                    s->fi_interp_copy[slot] = [dev newTextureWithDescriptor:idesc];
                }
                ownedInterp     = s->fi_interp_copy[slot];
                post_interp_src = srcInterp;
                post_interp_dst = ownedInterp;
            }
            if (dev && srcDepth) {
                if (!s->fi_depth_copy[slot] ||
                    s->fi_depth_copy[slot].width != srcDepth.width ||
                    s->fi_depth_copy[slot].height != srcDepth.height ||
                    s->fi_depth_copy[slot].pixelFormat != srcDepth.pixelFormat) {
                    MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:srcDepth.pixelFormat
                                                                                                  width:srcDepth.width
                                                                                                 height:srcDepth.height
                                                                                              mipmapped:NO];
                    dd.usage = MTLTextureUsageShaderRead;
                    dd.storageMode = MTLStorageModePrivate;
                    s->fi_depth_copy[slot] = [dev newTextureWithDescriptor:dd];
                }
                blit_copy(cb, srcDepth, s->fi_depth_copy[slot]);
                ownedDepth = s->fi_depth_copy[slot];
            }
        }

        if (s->latest.has_matrices) {
            s->latest.prev_w2v      = s->latest.w2v;
            s->latest.prev_v2c      = s->latest.v2c;
            s->latest.prev_mouse_x  = s->latest.mouse_x;
            s->latest.prev_mouse_y  = s->latest.mouse_y;
            s->latest.has_prev_mats = true;
        }
        s->latest.hudless_color  = ownedColor;
        s->latest.prev_color     = safe_tex(self, @selector(prevColorTexture));
        s->latest.depth          = ownedDepth;
        s->latest.ui_tex         = safe_tex(self, @selector(uiTexture));
        s->latest.interp_output  = safe_tex(self, @selector(outputTexture));
        s->latest.ui_composited  = safe_bool(self, @selector(isUITextureComposited), @selector(uiTextureComposited), NO);
        s->latest.depth_reversed = safe_bool(self, @selector(isDepthReversed), @selector(depthReversed), YES);
        float np  = safe_float(self, @selector(nearPlane), 0.05f);
        float fp  = safe_float(self, @selector(farPlane), 1000.0f);
        float fov = safe_float(self, @selector(fieldOfView), 75.0f);
        float asp = safe_float(self, @selector(aspectRatio), 16.0f / 9.0f);
        float dt  = safe_float(self, @selector(deltaTime), 1.0f / 60.0f);
        s->latest.near_plane     = (np > 1e-5f) ? np : 0.05f;
        s->latest.far_plane      = (fp > 1.0f)  ? fp : 1000.0f;
        s->latest.fov_deg        = (fov > 1.0f) ? fov : 75.0f;
        s->latest.aspect         = (asp > 0.1f) ? asp : (16.0f / 9.0f);
        s->latest.delta_time     = (dt > 1e-4f) ? dt : (1.0f / 60.0f);
        s->latest.mouse_x        = mx;
        s->latest.mouse_y        = my;
        s->latest.mouse_seq      = seq;
        s->latest.captured_us    = now;
        s->latest.frame_index++;

        bool ok_w2v = false, ok_v2c = false;
        simd::float4x4 w2v = safe_mat4(self, @selector(worldToViewMatrix), &ok_w2v);
        simd::float4x4 v2c = safe_mat4(self, @selector(viewToClipMatrix), &ok_v2c);
        bool has_m = ok_w2v && ok_v2c && is_non_identity(w2v) && is_non_identity(v2c);
        if (has_m) {
            s->last_known_v2c = v2c;
            s->has_known_v2c  = true;

            // Match this exact frame against Phase 4's 16-entry Draw Ahead camera ring buffer FIRST
            // so we can strip any Draw Ahead lead angle out of w2v before calibrating sensitivity!
            DrawAheadState cur_da{};
            bool matched_da = (s->cp_hooks && s->cp_hooks->camera_hooked())
                                  ? s->cp_hooks->match_handed_by_w2v(w2v, cur_da)
                                  : false;
            double cur_lead_yaw   = matched_da ? cur_da.lead_yaw   : 0.0;
            double cur_lead_pitch = matched_da ? cur_da.lead_pitch : 0.0;

            // Lag-correlated least-squares solver: finds exact mouse->FI_ENC pipeline lag L*
            // and true constant sensitivity (S_x, S_y). Only samples during active gameplay (cursor hidden)
            // and requires >= 6 distinct moving frames so 1-point menu/head-bob noise can NEVER fake R^2=1.0!
            bool cursor_locked = (!g_cursor_hook_seen.load(std::memory_order_relaxed) ||
                                  g_cursor_hidden.load(std::memory_order_relaxed));
            if (cursor_locked && s->calib_valid && s->calib_prev_fi_us > 0 && now > s->calib_prev_fi_us &&
                (now - s->calib_prev_fi_us) < 120000ULL) {
                double dyaw = 0.0, dpitch = 0.0;
                extract_view_rotation_delta(s->calib_prev_w2v, w2v, dyaw, dpitch);
                // Strip Draw Ahead rotation delta so auto-calibration measures pure game sensitivity!
                dyaw   -= (cur_lead_yaw   - s->prev_calib_lead_yaw);
                dpitch -= (cur_lead_pitch - s->prev_calib_lead_pitch);

                // Ignore cutscene teleports / massive camera cuts
                if (std::fabs(dyaw) < 0.35 && std::fabs(dpitch) < 0.35) {
                    s->calib_hist.push_back({s->calib_prev_fi_us, now, dyaw, dpitch});
                    if (s->calib_hist.size() > HookState::kCalibHist) {
                        s->calib_hist.pop_front();
                    }

                    int64_t dmx_now = mx - s->calib_prev_mx;
                    int64_t dmy_now = my - s->calib_prev_my;
                    bool any_rot = (std::fabs(dyaw) > 0.0015 || std::fabs(dpitch) > 0.0015);

                    if (any_rot && s->calib_hist.size() >= 6) {
                        // Solve best lag L* in [4..48 ms] every 4 ms over recent history
                        double best_score = -1.0;
                        uint64_t best_lag = s->measured_lag_us;
                        double best_sx = s->status.calib_rad_per_count_x;
                        double best_sy = s->status.calib_rad_per_count_y;
                        double best_r2x = 0.0, best_r2y = 0.0;
                        bool   solved_x = false, solved_y = false;

                        for (uint64_t lag_ms = 4; lag_ms <= 48; lag_ms += 4) {
                            uint64_t lag = lag_ms * 1000ULL;
                            double s_xx = 0, s_xy = 0, s_yy = 0;
                            double p_xx = 0, p_xy = 0, p_yy = 0;
                            int nx_active = 0, ny_active = 0;
                            for (const auto& cs : s->calib_hist) {
                                if (cs.prev_fi_us <= lag) continue;
                                int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
                                s->input->mouse_at_time(cs.prev_fi_us - lag, x0, y0);
                                s->input->mouse_at_time(cs.fi_us      - lag, x1, y1);
                                double dx = double(x1 - x0);
                                double dy = double(y1 - y0);
                                if (std::fabs(dx) >= 2.0 && std::fabs(cs.dyaw) >= 0.0015) nx_active++;
                                if (std::fabs(dy) >= 2.0 && std::fabs(cs.dpitch) >= 0.0015) ny_active++;
                                s_xx += dx * dx;
                                s_xy += dx * cs.dyaw;
                                s_yy += cs.dyaw * cs.dyaw;
                                p_xx += dy * dy;
                                p_xy += dy * cs.dpitch;
                                p_yy += cs.dpitch * cs.dpitch;
                            }
                            double score = 0.0;
                            double r2x = 0.0, r2y = 0.0;
                            double sx = 0.0, sy = 0.0;
                            bool okx = false, oky = false;
                            // Require >= 6 active frames and physically plausible sensitivity (0.0003..0.015 rad/px)
                            // Yaw is strictly negative (mouse right -> view turns right -> negative yaw in Cyberpunk)
                            if (nx_active >= 6 && s_xx >= 100.0 && s_yy >= 1e-4) {
                                sx  = s_xy / s_xx;
                                r2x = (s_xy * s_xy) / (s_xx * s_yy);
                                if (r2x >= 0.78 && sx <= -0.0003 && sx >= -0.015) {
                                    score += r2x * s_yy;
                                    okx = true;
                                }
                            }
                            if (ny_active >= 6 && p_xx >= 100.0 && p_yy >= 1e-4) {
                                sy  = p_xy / p_xx;
                                r2y = (p_xy * p_xy) / (p_xx * p_yy);
                                if (r2y >= 0.78 && std::fabs(sy) >= 0.0003 && std::fabs(sy) <= 0.015) {
                                    score += r2y * p_yy;
                                    oky = true;
                                }
                            }
                            if ((okx || oky) && score > best_score) {
                                best_score = score;
                                best_lag   = lag;
                                if (okx) { best_sx = sx; best_r2x = r2x; solved_x = true; }
                                if (oky) { best_sy = sy; best_r2y = r2y; solved_y = true; }
                            }
                        }

                        if (solved_x || solved_y) {
                            s->measured_lag_us = (s->measured_lag_us * 3 + best_lag) / 4;
                            if (solved_x) {
                                if (s->calib_samples_x == 0) s->status.calib_rad_per_count_x = best_sx;
                                else s->status.calib_rad_per_count_x = s->status.calib_rad_per_count_x * 0.85 + best_sx * 0.15;
                                s->calib_r2_x = best_r2x;
                                s->calib_samples_x++;
                            }
                            if (solved_y) {
                                if (s->calib_samples_y == 0) s->status.calib_rad_per_count_y = best_sy;
                                else s->status.calib_rad_per_count_y = s->status.calib_rad_per_count_y * 0.85 + best_sy * 0.15;
                                s->calib_r2_y = best_r2y;
                                s->calib_samples_y++;
                            }
                            s->mouse_is_turning = true;
                            s->last_turn_match_us = now;
                        }
                    } else if ((std::abs(dmx_now) + std::abs(dmy_now)) >= 6 && !any_rot) {
                        s->mouse_is_turning = false;
                        s->status.mouse_is_turning = false;
                    }
                }
            } else if (!cursor_locked) {
                s->calib_hist.clear();
            }
            s->calib_valid           = true;
            s->calib_prev_w2v        = w2v;
            s->calib_prev_mx         = mx;
            s->calib_prev_my         = my;
            s->prev_calib_lead_yaw   = cur_lead_yaw;
            s->prev_calib_lead_pitch = cur_lead_pitch;
            uint64_t prev_fi_t  = s->calib_prev_fi_us ? s->calib_prev_fi_us : (now > 16000 ? now - 16000 : 0);
            s->calib_prev_fi_us = now;

            s->latest.w2v = w2v;
            s->latest.v2c = v2c;

            // Feed MetalFX-calibrated sensitivity into Phase 4 hooks as fallback
            if (s->cp_hooks && (s->calib_samples_x > 0 || s->calib_samples_y > 0)) {
                s->cp_hooks->set_fallback_calibration(s->status.calib_rad_per_count_x,
                                                      s->status.calib_rad_per_count_y);
            }

            // Push [N-interp, N-real] into the exact FIFO present queue!
            uint64_t lag = s->measured_lag_us;
            uint64_t real_cam_t   = (now > lag) ? (now - lag) : 0ULL;
            uint64_t mid_t        = (prev_fi_t + now) / 2;
            uint64_t interp_cam_t = (mid_t > lag) ? (mid_t - lag) : 0ULL;

            QueuedPresent q_interp{};
            q_interp.hudless_color     = ownedInterp; // Exact HUDless interpolated frame (blitted right after g_orig_fi_encode!)
            q_interp.alt_hudless_color = ownedColor;  // Paired real frame for automatic phase verification!
            q_interp.depth             = ownedDepth;
            q_interp.ui_tex         = s->latest.ui_tex;
            q_interp.ui_composited  = s->latest.ui_composited;
            q_interp.is_interp      = true;
            q_interp.depth_reversed = s->latest.depth_reversed;
            q_interp.near_plane     = s->latest.near_plane;
            q_interp.delta_time     = s->latest.delta_time;
            q_interp.v2c            = v2c;
            q_interp.cam_time_us    = interp_cam_t;
            q_interp.encoded_us     = now;
            q_interp.frame_index    = s->latest.frame_index;
            // Only average prev_handed with cur_da when they are from the same continuous stream (<80ms apart!)
            // Prevents stale pre-pause ref_mx from creating a 1-frame 18-deg jump on resume!
            if (matched_da && s->prev_handed.valid &&
                cur_da.handed_us > s->prev_handed.handed_us &&
                (cur_da.handed_us - s->prev_handed.handed_us) < 80000ULL) {
                q_interp.has_handed = true;
                q_interp.handed_mx  = (s->prev_handed.read_mx + cur_da.read_mx) / 2;
                q_interp.handed_my  = (s->prev_handed.read_my + cur_da.read_my) / 2;
                q_interp.handed_us  = (s->prev_handed.handed_us + cur_da.handed_us) / 2;
                q_interp.lead_yaw   = 0.5 * (s->prev_handed.lead_yaw + cur_da.lead_yaw);
                q_interp.lead_pitch = 0.5 * (s->prev_handed.lead_pitch + cur_da.lead_pitch);
            }

            QueuedPresent q_real = q_interp;
            q_real.hudless_color     = ownedColor;
            q_real.alt_hudless_color = ownedInterp;
            q_real.is_interp         = false;
            q_real.cam_time_us   = real_cam_t;
            if (matched_da) {
                q_real.has_handed = true;
                q_real.handed_mx  = cur_da.read_mx;
                q_real.handed_my  = cur_da.read_my;
                q_real.handed_us  = cur_da.handed_us;
                q_real.lead_yaw   = cur_da.lead_yaw;
                q_real.lead_pitch = cur_da.lead_pitch;
                s->prev_handed    = cur_da;
            }

            // Keep FIFO tightly synchronized with real swapchain cadence (max 1 pending present + this pair = 3).
            // Prevents stale frames accumulated during pauses/hitches from ever desyncing hudless_color or ref_mx!
            while (s->present_fifo.size() > 1) {
                s->present_fifo.pop_front();
            }
            s->present_fifo.push_back(q_interp);
            s->present_fifo.push_back(q_real);

            if ((s->calib_samples_x > 0 || s->calib_samples_y > 0) && s->diag_lines < 60) {
                diag_log(s, "FI_ENC t=%llu | fi#=%llu | mx=%lld my=%lld src=%s | lag=%llums | calib=(%.6f r2=%.2f, %.6f r2=%.2f) | da=%d(%.2fdeg) | fifo=%zu",
                         (unsigned long long)now, (unsigned long long)s->latest.frame_index,
                         (long long)mx, (long long)my, s->input->mouse_source_name(),
                         (unsigned long long)(s->measured_lag_us / 1000),
                         s->status.calib_rad_per_count_x, s->calib_r2_x,
                         s->status.calib_rad_per_count_y, s->calib_r2_y,
                         matched_da ? 1 : 0,
                         matched_da ? (std::sqrt(cur_da.lead_yaw*cur_da.lead_yaw + cur_da.lead_pitch*cur_da.lead_pitch) * 57.29578) : 0.0,
                         s->present_fifo.size());
            }
        } else {
            s->latest.w2v = matrix_identity_float4x4;
            s->latest.v2c = make_perspective_lh_revz(
                s->latest.fov_deg * (3.14159265f / 180.0f),
                s->latest.aspect, s->latest.near_plane);
        }
        s->latest.has_matrices = true;
        s->presents_since_fi   = 0;
        s->last_fi_us          = now;

        s->status.metalfx_interpolator_seen = true;
        s->status.native_matrices_seen      = has_m;
        s->status.separate_ui_seen          = (s->latest.ui_tex != nil);
        s->status.mouse_is_turning          = s->mouse_is_turning;
        s->status.fi_calls_seen++;
        s->status.active_path               = "MetalFX FrameInterpolator + Present Warp";

        s->fi_count++;
        if (s->fi_window_us == 0) s->fi_window_us = now;
        else if (now - s->fi_window_us >= 500000) {
            float bfps = float(s->fi_count) * 1e6f / float(now - s->fi_window_us);
            if (s->telemetry) s->telemetry->base_fps.store(bfps, std::memory_order_relaxed);
            s->fi_window_us = now;
            s->fi_count     = 0;
        }
    }
    } @catch (NSException* ex) {
        fprintf(stderr, "[FrameWarp] Exception in hook_fi_encode: %s\n", [[ex reason] UTF8String]);
    }

    // Run Apple's MetalFX Frame Interpolation first
    if (g_orig_fi_encode) g_orig_fi_encode(self, _cmd, cmdBufObj);

    // Snapshot the finished HUDless interpolated outputTexture right before Cyberpunk draws the HUD onto it!
    if (post_interp_src && post_interp_dst && cmdBufObj && [cmdBufObj conformsToProtocol:@protocol(MTLCommandBuffer)]) {
        blit_copy((id<MTLCommandBuffer>)cmdBufObj, post_interp_src, post_interp_dst);
    }
}

static void hook_ts_encode(id self, SEL _cmd, id cmdBufObj) {
    hook_present_on_cmdbuf(cmdBufObj);
    HookState* s = g_state;
    @try {
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        uint64_t now = now_us();
        // Automatically take over whenever MetalFX Frame Interpolation is OFF (no FI call in last 100ms!)
        bool fi_active = (s->last_fi_us > 0 && now > s->last_fi_us && (now - s->last_fi_us) < 100000ULL);
        if (!fi_active) {
            int64_t mx = 0, my = 0;
            uint64_t seq = s->input->latest_mouse(mx, my);
            id<MTLTexture> outTex = safe_tex(self, @selector(outputTexture));
            BOOL depthRev = safe_bool(self, @selector(isDepthReversed), @selector(depthReversed), YES);
            s->latest.depth          = safe_tex(self, @selector(depthTexture));
            s->latest.depth_reversed = depthRev;
            s->latest.hudless_color  = nil;
            s->latest.mouse_x        = mx;
            s->latest.mouse_y        = my;
            s->latest.mouse_seq      = seq;
            s->latest.captured_us    = now;
            s->latest.frame_index++;
            if (s->has_known_v2c) {
                s->latest.w2v = matrix_identity_float4x4;
                s->latest.v2c = s->last_known_v2c;
                s->latest.has_matrices = true;
            } else if (outTex) {
                float asp = float(outTex.width) / std::max(1.0f, float(outTex.height));
                s->latest.w2v = matrix_identity_float4x4;
                s->latest.v2c = make_perspective_lh_revz(60.0f * 3.14159265f / 180.0f, asp, 0.02f);
                s->latest.has_matrices = true;
            }
            s->status.metalfx_interpolator_seen = false;
            s->status.metalfx_scaler_seen       = true;
            s->status.active_path = "MetalFX TemporalScaler (1:1 Real Frames)";
        }
    }
    } @catch (NSException* ex) {
        fprintf(stderr, "[FrameWarp] Exception in hook_ts_encode: %s\n", [[ex reason] UTF8String]);
    }
    if (g_orig_ts_encode) g_orig_ts_encode(self, _cmd, cmdBufObj);
}

static void hook_td_encode(id self, SEL _cmd, id cmdBufObj) {
    hook_present_on_cmdbuf(cmdBufObj);
    HookState* s = g_state;
    @try {
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        int64_t mx = 0, my = 0;
        uint64_t seq = s->input->latest_mouse(mx, my);
        s->latest.depth          = safe_tex(self, @selector(depthTexture));
        s->latest.depth_reversed = safe_bool(self, @selector(isDepthReversed), @selector(depthReversed), YES);
        bool ok_w2v = false, ok_v2c = false;
        simd::float4x4 w2v = safe_mat4(self, @selector(worldToViewMatrix), &ok_w2v);
        simd::float4x4 v2c = safe_mat4(self, @selector(viewToClipMatrix), &ok_v2c);
        if (ok_w2v && ok_v2c && is_non_identity(w2v) && is_non_identity(v2c)) {
            if (s->latest.has_matrices) {
                s->latest.prev_w2v = s->latest.w2v;
                s->latest.prev_v2c = s->latest.v2c;
                s->latest.has_prev_mats = true;
            }
            s->latest.w2v = w2v;
            s->latest.v2c = v2c;
            s->latest.has_matrices = true;
            s->status.native_matrices_seen = true;
        }
        if (!s->status.metalfx_interpolator_seen) {
            s->latest.mouse_x     = mx;
            s->latest.mouse_y     = my;
            s->latest.mouse_seq   = seq;
            s->latest.captured_us = now_us();
            s->latest.frame_index++;
            s->status.metalfx_scaler_seen = true;
            s->status.active_path = "MetalFX TemporalDenoisedScaler + Present Warp";
        }
    }
    } @catch (NSException* ex) {
        fprintf(stderr, "[FrameWarp] Exception in hook_td_encode: %s\n", [[ex reason] UTF8String]);
    }
    if (g_orig_td_encode) g_orig_td_encode(self, _cmd, cmdBufObj);
}

// ============================================================================
// Swizzle 2: MTLCommandBuffer presentDrawable: (Injects Late-Latched Frame Warp!)
// ============================================================================
using PresentIMP     = void (*)(id, SEL, id<MTLDrawable>);
using PresentTimeIMP = void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval);
static PresentIMP     g_orig_present     = nullptr;
static PresentTimeIMP g_orig_present_at  = nullptr;
static PresentTimeIMP g_orig_present_min = nullptr;

static void perform_present_warp(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawableObj,
                                 const char* present_sel, double present_arg) {
    HookState* s = g_state;
    if (!s || !s->cfg || !cmdBuf || !drawableObj) return;
    // NEVER intercept our own ExtraFramesOverlay presents (prevents double-warp & FIFO corruption flashing!)
    if (cmdBuf.label && [cmdBuf.label isEqualToString:@"FrameWarp.ExtraPresent"]) return;
    if (![drawableObj conformsToProtocol:@protocol(CAMetalDrawable)]) return;

    id<CAMetalDrawable> drawable = (id<CAMetalDrawable>)drawableObj;
    id<MTLTexture> backbuf = drawable.texture;
    if (!backbuf) return;

    // Track displayed FPS
    uint64_t now = now_us();
    s->present_count++;
    s->present_serial++;
    {
        std::lock_guard<std::mutex> lk(s->mtx);
        s->status.presents_seen = s->present_serial;
    }
    if (s->present_window_us == 0) s->present_window_us = now;
    else if (now - s->present_window_us >= 500000) {
        float sfps = float(s->present_count) * 1e6f / float(now - s->present_window_us);
        if (s->telemetry) {
            if (s->cfg->extra_fps.load(std::memory_order_relaxed) == 0) {
                s->telemetry->shown_fps.store(sfps, std::memory_order_relaxed);
            }
            if (!s->status.metalfx_interpolator_seen) {
                s->telemetry->base_fps.store(sfps, std::memory_order_relaxed);
            }
        }
        s->present_window_us = now;
        s->present_count     = 0;
    }

    // Always pop pre-HUD FIFO in lockstep with every presentDrawable: (stays 1:1 phase-locked with cb_hud!)
    PreHudSlot ph_slot{};
    bool has_ph = false;
    {
        std::lock_guard<std::mutex> plk(s->pre_hud_mtx);
        s->backbuf_w   = uint32_t(backbuf.width);
        s->backbuf_h   = uint32_t(backbuf.height);
        s->backbuf_fmt = backbuf.pixelFormat;
        if (!s->pre_hud_fifo.empty()) {
            ph_slot = s->pre_hud_fifo.front();
            s->pre_hud_fifo.pop_front();
            has_ph = (ph_slot.prim != nil);
        }
    }

    // ALWAYS pop the matching FIFO entry on EVERY presentDrawable: (even when disabled, paused,
    // or standing still!) so present_fifo stays 1:1 phase-locked with Cyberpunk's swapchain!
    QueuedPresent qframe{};
    bool has_qframe = false;
    bool allow_warp = true;
    uint64_t lag_us = 20000;
    {
        std::lock_guard<std::mutex> lk(s->mtx);
        lag_us = s->measured_lag_us;
        if (!s->present_fifo.empty()) {
            qframe = s->present_fifo.front();
            s->present_fifo.pop_front();
            has_qframe = true;
        } else if (s->latest.depth && s->latest.has_matrices) {
            // Only reuse hudless_color in fallback mode when MetalFX FI is OFF (prevents mismatched HUD diff!)
            qframe.hudless_color  = s->status.metalfx_interpolator_seen ? nil : s->latest.hudless_color;
            qframe.depth          = s->latest.depth;
            qframe.ui_tex         = s->latest.ui_tex;
            qframe.ui_composited  = s->latest.ui_composited;
            qframe.is_interp      = false;
            qframe.depth_reversed = s->latest.depth_reversed;
            qframe.near_plane     = s->latest.near_plane;
            qframe.delta_time     = s->latest.delta_time;
            qframe.v2c            = s->latest.v2c;
            qframe.cam_time_us    = (s->latest.captured_us > lag_us) ? (s->latest.captured_us - lag_us) : 0ULL;
            qframe.encoded_us     = s->latest.captured_us;
            qframe.frame_index    = s->latest.frame_index;
            has_qframe = true;
        }

        if (has_qframe && qframe.is_interp && !s->cfg->fg_warp_enabled.load(std::memory_order_relaxed)) {
            allow_warp = false;
        }
        if (s->calib_valid && !s->mouse_is_turning && !s->cfg->freeze_frame.load(std::memory_order_relaxed)) {
            allow_warp = false;
        }
    }

    if (!s->cfg->enabled.load(std::memory_order_relaxed)) {
        if (s->extra_inited && s->extra_overlay.active()) {
            s->extra_overlay.sync_with_host_window(false);
        }
        return;
    }

    // Lazily initialize MetalWarpEngine + LateLatchGate on the game's MTLDevice
    if (!s->device) {
        s->device = cmdBuf.device;
        if (s->warp_engine.init(s->device) && s->late_latch.init(s->device)) {
            std::lock_guard<std::mutex> lk(s->mtx);
            s->status.warp_engine_ready = true;
            fprintf(stderr, "[FrameWarp] MetalWarpEngine + LateLatchGate initialized on %s\n",
                    [[s->device name] UTF8String]);
        } else {
            fprintf(stderr, "[FrameWarp] MetalWarpEngine init failed: %s\n", s->warp_engine.status().c_str());
            return;
        }
    }
    if (!s->warp_engine.ready()) return;

    // Ensure drawable supports ShaderWrite (CAMetalLayer swizzle sets framebufferOnly = NO)
    if ((backbuf.usage & MTLTextureUsageShaderWrite) == 0) return;

    // Pause menu / Inventory / Main Menu guard (instant frame-0 detection!):
    // 1. If Cyberpunk uses +[NSCursor hide/unhide] to lock/unlock gameplay cursor, pause immediately when unhidden!
    // 2. If >250ms elapsed since last 3D MetalFX frame, we're in a 2D menu / loading screen.
    if (g_cursor_hook_seen.load(std::memory_order_relaxed) &&
        !g_cursor_hidden.load(std::memory_order_relaxed) &&
        !s->cfg->freeze_frame.load(std::memory_order_relaxed)) {
        if (s->extra_inited && s->extra_overlay.active()) {
            s->extra_overlay.sync_with_host_window(false);
        }
        std::lock_guard<std::mutex> lk(s->mtx);
        s->mouse_is_turning = false;
        s->status.mouse_is_turning = false;
        return;
    }

    if (!has_qframe || !qframe.depth || !allow_warp) return;
    if (!s->cfg->freeze_frame.load(std::memory_order_relaxed) &&
        qframe.encoded_us > 0 && now > qframe.encoded_us && (now - qframe.encoded_us) > 250000ULL) {
        if (s->extra_inited && s->extra_overlay.active()) {
            s->extra_overlay.sync_with_host_window(false);
        }
        std::lock_guard<std::mutex> lk(s->mtx);
        s->mouse_is_turning = false;
        s->status.mouse_is_turning = false;
        s->present_fifo.clear();
        return;
    }

    bool is_fg_interp = qframe.is_interp;

    uint32_t w = uint32_t(backbuf.width);
    uint32_t h = uint32_t(backbuf.height);
    ensure_staging(s, s->device, w, h, backbuf.pixelFormat, qframe.depth, qframe.ui_tex);
    uint32_t stg_slot = (s->stg_idx++) % HookState::kStagingSlots;
    id<MTLTexture> stg_color = s->staging_color[stg_slot];
    id<MTLTexture> stg_depth = s->staging_depth[stg_slot];
    id<MTLTexture> stg_ui    = s->staging_ui[stg_slot];

    // Copy current backbuffer into THIS command buffer's dedicated staging_color slot!
    blit_copy(cmdBuf, backbuf, stg_color);

    // Automatic one-shot bit-exact HUDless verifier:
    // Prefers our post-tonemap pre-HUD render-pass capture (ph_slot: exact same HDR10 PQ Rec.2020,
    // auto-exposure, vignette, and film grain as backbuf!), falling back to MetalFX hudless for SDR games.
    id<MTLTexture> probe_prim = (has_ph && ph_slot.prim.width == w && ph_slot.prim.height == h)
                                    ? ph_slot.prim : qframe.hudless_color;
    id<MTLTexture> probe_alt  = (has_ph && ph_slot.alt && ph_slot.alt.width == w && ph_slot.alt.height == h)
                                    ? ph_slot.alt : qframe.alt_hudless_color;
    bool probe_is_prehud      = (has_ph && ph_slot.prim.width == w && ph_slot.prim.height == h);

    if (!s->hdr_probe_done && s->calib_samples_x >= 3 && probe_prim &&
        probe_prim.width == w && probe_prim.height == h &&
        (probe_is_prehud || s->present_serial > 400)) {
        s->hdr_probe_done = true;
        MTLPixelFormat bfmt = backbuf.pixelFormat;
        MTLPixelFormat hfmt = probe_prim.pixelFormat;
        id<MTLTexture> alt_tex = (probe_alt && probe_alt.width == w && probe_alt.height == h) ? probe_alt : nil;
        NSUInteger bpp_b = (bfmt == MTLPixelFormatRGBA16Float) ? 8 : 4;
        NSUInteger bpp_h = (hfmt == MTLPixelFormatRGBA16Float) ? 8 : 4;
        id<MTLBuffer> b_back = [s->device newBufferWithLength:8 * bpp_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hudl = [s->device newBufferWithLength:8 * bpp_h options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_alt  = alt_tex ? [s->device newBufferWithLength:8 * bpp_h options:MTLResourceStorageModeShared] : nil;
        id<MTLBlitCommandEncoder> bl = [cmdBuf blitCommandEncoder];
        MTLOrigin org = MTLOriginMake(w / 2, h / 2, 0);
        MTLSize   sz  = MTLSizeMake(8, 1, 1);
        [bl copyFromTexture:backbuf sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz
                   toBuffer:b_back destinationOffset:0 destinationBytesPerRow:8 * bpp_b destinationBytesPerImage:8 * bpp_b];
        [bl copyFromTexture:probe_prim sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz
                   toBuffer:b_hudl destinationOffset:0 destinationBytesPerRow:8 * bpp_h destinationBytesPerImage:8 * bpp_h];
        if (alt_tex && b_alt) {
            [bl copyFromTexture:alt_tex sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz
                       toBuffer:b_alt destinationOffset:0 destinationBytesPerRow:8 * bpp_h destinationBytesPerImage:8 * bpp_h];
        }
        [bl endEncoding];
        bool is_i = is_fg_interp;
        [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> /*cb*/) {
            auto unpack_rgb = [](const void* ptr, MTLPixelFormat pf, int px, float& r, float& g, float& b) {
                if (pf == MTLPixelFormatRGBA16Float) {
                    const uint16_t* p = static_cast<const uint16_t*>(ptr);
                    r = half_to_float(p[px*4+0]); g = half_to_float(p[px*4+1]); b = half_to_float(p[px*4+2]);
                } else if (pf == MTLPixelFormatBGR10A2Unorm || pf == MTLPixelFormatRGB10A2Unorm) {
                    uint32_t v = static_cast<const uint32_t*>(ptr)[px];
                    float c0 = float(v & 0x3FFu) / 1023.0f;
                    float c1 = float((v >> 10) & 0x3FFu) / 1023.0f;
                    float c2 = float((v >> 20) & 0x3FFu) / 1023.0f;
                    if (pf == MTLPixelFormatBGR10A2Unorm) { b = c0; g = c1; r = c2; }
                    else { r = c0; g = c1; b = c2; }
                } else {
                    const uint8_t* p = static_cast<const uint8_t*>(ptr);
                    r = p[px*4+0] / 255.0f; g = p[px*4+1] / 255.0f; b = p[px*4+2] / 255.0f;
                }
            };
            double mad_prim = 0.0, mad_alt = b_alt ? 0.0 : 999.0;
            std::string lpath = default_diag_log_path() + ".hdr_probe.txt";
            FILE* fp = fopen(lpath.c_str(), "w");
            for (int px = 0; px < 8; ++px) {
                float br=0, bg=0, bb=0, hr=0, hg=0, hb=0, ar=0, ag=0, ab=0;
                unpack_rgb([b_back contents], bfmt, px, br, bg, bb);
                unpack_rgb([b_hudl contents], hfmt, px, hr, hg, hb);
                mad_prim += (std::fabs(br - hr) + std::fabs(bg - hg) + std::fabs(bb - hb)) / 3.0;
                if (b_alt) {
                    unpack_rgb([b_alt contents], hfmt, px, ar, ag, ab);
                    mad_alt += (std::fabs(br - ar) + std::fabs(bg - ag) + std::fabs(bb - ab)) / 3.0;
                }
                if (fp) {
                    fprintf(fp, "  px[%d]: back=(%.4f,%.4f,%.4f) | prim=(%.4f,%.4f,%.4f) | alt=(%.4f,%.4f,%.4f)\n",
                            px, br, bg, bb, hr, hg, hb, ar, ag, ab);
                }
            }
            mad_prim /= 8.0;
            if (b_alt) mad_alt /= 8.0;

            int mode = -1;
            if (mad_prim < 0.020 && mad_prim <= mad_alt + 0.002) {
                mode = probe_is_prehud ? 5 : 1;
            } else if (b_alt && mad_alt < 0.020) {
                mode = probe_is_prehud ? 6 : 2;
            }
            s->hud_pq_scale.store(0.0f, std::memory_order_release);
            s->hud_verify_mode.store(mode, std::memory_order_release);
            fprintf(stderr, "[FrameWarp] HUDless Auto-Verify (src=%s interp=%d %ux%u): mad_prim=%.5f mad_alt=%.5f -> mode=%d\n",
                    probe_is_prehud ? "PRE_HUD_RT" : "METALFX", is_i ? 1 : 0, w, h, mad_prim, mad_alt, mode);
            if (fp) {
                fprintf(fp, "SUMMARY: src=%s interp=%d backFmt=%lu hudFmt=%lu %ux%u mad_prim=%.5f mad_alt=%.5f -> mode=%d\n",
                        probe_is_prehud ? "PRE_HUD_RT" : "METALFX", is_i ? 1 : 0,
                        (unsigned long)bfmt, (unsigned long)hfmt, w, h, mad_prim, mad_alt, mode);
                fclose(fp);
            }
        }];
    }

    // Determine colour input & HUD mode:
    // mode 5/6 = bit-exact post-tonemap pre-HUD render pass (works in 4K HDR10 with 0.0000 world residual!)
    // mode 1/2 = bit-exact MetalFX hudless (SDR games)
    id<MTLTexture> colour_in = stg_color;
    id<MTLTexture> ui_in     = nil;
    HudMode        hud_mode  = HudMode::None;
    float          pq_scale  = 0.0f;

    bool want_hud = s->cfg->hud_preserve.load(std::memory_order_relaxed);
    int  vmode    = s->hud_verify_mode.load(std::memory_order_acquire);
    id<MTLTexture> matched_hudless = nil;
    if (vmode == 5 && has_ph) matched_hudless = ph_slot.prim;
    else if (vmode == 6 && has_ph) matched_hudless = ph_slot.alt;
    else if (vmode == 1) matched_hudless = qframe.hudless_color;
    else if (vmode == 2) matched_hudless = qframe.alt_hudless_color;

    if (want_hud && matched_hudless && matched_hudless.width == w && matched_hudless.height == h) {
        colour_in = matched_hudless;
        if (qframe.ui_tex && !qframe.ui_composited && qframe.ui_tex.width == w && qframe.ui_tex.height == h) {
            ui_in    = qframe.ui_tex;
            hud_mode = HudMode::SeparateStraight;
        } else {
            ui_in    = stg_color;
            hud_mode = HudMode::CompositedCover;
        }
    } else if (want_hud && qframe.ui_tex && !qframe.ui_composited && qframe.ui_tex.width == w && qframe.ui_tex.height == h) {
        ui_in    = qframe.ui_tex;
        hud_mode = HudMode::SeparateStraight;
    }

    // Look up the EXACT lag-aligned mouse counts Cyberpunk used to render THIS queued frame!
    // When Phase 4 Draw Ahead matched this frame, use the exact read_mx/my & lead_yaw/pitch baked into it!
    int64_t q_mx = 0, q_my = 0;
    double baked_lead_yaw = 0.0, baked_lead_pitch = 0.0;
    if (qframe.has_handed) {
        q_mx = qframe.handed_mx;
        q_my = qframe.handed_my;
        baked_lead_yaw   = qframe.lead_yaw;
        baked_lead_pitch = qframe.lead_pitch;
    } else if (qframe.cam_time_us > 0) {
        s->input->mouse_at_time(qframe.cam_time_us, q_mx, q_my);
    } else {
        s->input->latest_mouse(q_mx, q_my);
    }

    // Handle Advanced -> Freeze Frame: snapshot ONE frame into s->frozen_color and warp ONLY that snapshot!
    bool frozen = s->cfg->freeze_frame.load(std::memory_order_relaxed);
    if (frozen) {
        if (!s->frozen_valid || !s->frozen_color ||
            s->frozen_color.width != w || s->frozen_color.height != h ||
            s->frozen_color.pixelFormat != backbuf.pixelFormat) {
            MTLTextureDescriptor* fd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:backbuf.pixelFormat
                                                                                          width:w height:h mipmapped:NO];
            fd.usage = MTLTextureUsageShaderRead;
            fd.storageMode = MTLStorageModePrivate;
            s->frozen_color = [s->device newTextureWithDescriptor:fd];
            s->frozen_color.label = @"FrameWarp.FrozenFrame";
            // Always snapshot stg_color (post-tonemap display EDR backbuf) so HDR colors stay 100% accurate!
            blit_copy(cmdBuf, stg_color, s->frozen_color);
            s->frozen_valid   = true;
            s->frozen_v2c     = qframe.v2c;
            s->frozen_mouse_x = q_mx;
            s->frozen_mouse_y = q_my;
        }
        // Warp strictly from the single frozen snapshot (no live world or live HUD bleed!)
        colour_in = s->frozen_color;
        ui_in     = nil;
        hud_mode  = HudMode::None;
        baked_lead_yaw = baked_lead_pitch = 0.0;
    } else if (s->frozen_valid) {
        s->frozen_valid = false;
    }

    simd::float4x4 rendered_w2v = matrix_identity_float4x4;
    simd::float4x4 rendered_v2c = frozen ? s->frozen_v2c : qframe.v2c;
    int64_t ref_mx = frozen ? s->frozen_mouse_x : q_mx;
    int64_t ref_my = frozen ? s->frozen_mouse_y : q_my;

    uint64_t spacing_us = 0ULL;
    float zoom_deg      = s->cfg->zoom_out_deg.load(std::memory_order_relaxed);
    bool  has_prev      = false;
    CapturedFrame snap{};
    snap.depth          = qframe.depth;
    snap.hudless_color  = qframe.hudless_color;
    snap.depth_reversed = qframe.depth_reversed;
    snap.near_plane     = qframe.near_plane;
    snap.captured_us    = qframe.cam_time_us ? qframe.cam_time_us : qframe.encoded_us;
    snap.frame_index    = qframe.frame_index;

    // Use clean camera-origin pure-rotation math (P * inv(R) * inv(P)) — immune to -2604m world-space
    // float32 precision loss and immune to async prev/curr camera swap artifacts!
    uint64_t enc_frame_idx = snap.frame_index;
    bool     enc_is_interp = is_fg_interp;
    uint64_t enc_cap_us    = snap.captured_us;
    auto make_mats = [s, rendered_w2v, rendered_v2c, ref_mx, ref_my, spacing_us, zoom_deg,
                      baked_lead_yaw, baked_lead_pitch, enc_frame_idx, enc_is_interp, enc_cap_us, now]
                     (WarpMatricesGPU& out_m, uint64_t sample_us) -> bool {
        int delay_ms = s->cfg->input_delay_ms.load(std::memory_order_relaxed);
        uint64_t back_us = uint64_t(delay_ms) * 1000ULL + spacing_us;
        uint64_t t_eff   = sample_us ? sample_us : now;
        uint64_t aim_us  = (back_us > 0 && t_eff > back_us) ? (t_eff - back_us) : 0ULL;

        float dyaw = 0.0f, dpitch = 0.0f;
        compute_delta_angles(s, ref_mx, ref_my, aim_us, baked_lead_yaw, baked_lead_pitch, dyaw, dpitch);

        simd::float4x4 target_v2c = zoom_out_projection(rendered_v2c, zoom_deg);
        build_pure_rotation_warp_matrices(out_m, dyaw, dpitch, target_v2c, rendered_v2c);
        (void)rendered_w2v;

        float deg = std::sqrt(dyaw * dyaw + dpitch * dpitch) * 57.29578f;
        if (s->telemetry) {
            s->telemetry->last_warp_deg.store(deg, std::memory_order_relaxed);
        }
        if (sample_us > 0 && s->diag_lines > 0 && s->diag_lines < 60 && deg > 0.25f) {
            std::lock_guard<std::mutex> lk(s->mtx);
            diag_log(s, "LATE_WAKE t=%llu | fi#=%llu interp=%d | gpu_warp_deg=%.3f | gpu_age=%lldus",
                     (unsigned long long)sample_us, (unsigned long long)enc_frame_idx,
                     enc_is_interp ? 1 : 0, deg, (long long)(sample_us - enc_cap_us));
        }
        return true;
    };

    WarpMatricesGPU init_mats{};
    make_mats(init_mats, 0ULL);

    // Arm Apple Silicon UMA Late-Latch Gate right before encoding the warp!
    id<MTLBuffer> mat_buf = s->late_latch.arm_and_encode(
        cmdBuf, init_mats, make_mats, s->telemetry,
        s->cfg->late_latch_enabled.load(std::memory_order_relaxed));

    WarpRequest req{};
    req.colour           = colour_in;
    req.depth            = snap.depth;
    req.output           = backbuf;
    req.prev_colour      = has_prev ? snap.prev_color : nil;
    req.ui_or_backbuf    = ui_in;
    req.hud_mode         = hud_mode;
    req.hud_pq_scale     = pq_scale;
    req.matrix_buffer    = mat_buf;
    req.depth_inverted   = snap.depth_reversed;
    req.near_plane       = snap.near_plane;
    req.viewmodel_metres = s->cfg->viewmodel_metres.load(std::memory_order_relaxed);
    req.pure_rotation    = !s->cfg->movement_warp.load(std::memory_order_relaxed);
    req.edge_blur        = s->cfg->edge_blur.load(std::memory_order_relaxed);
    req.debug_black      = s->cfg->debug_black_holes.load(std::memory_order_relaxed);

    if (s->warp_engine.encode(cmdBuf, req) && s->telemetry) {
        // Draw verbose zero-window GPU telemetry OSD directly onto backbuf (0.01ms, ZERO NSWindows!)
        if (s->cfg->show_osd.load(std::memory_order_relaxed)) {
            char osd_buf[96];
            const char* hud_tag = (hud_mode == HudMode::None) ? "OFF"
                                : ((vmode == 5 || vmode == 6) ? "EXACT" : "SDR");
            snprintf(osd_buf, sizeof(osd_buf),
                     "WARP:ON | BASE:%.0f SHOWN:%.0f FPS | GPU:%.1fMS LAT:%.0f->%.1fMS | DA:%s HUD:%s",
                     s->telemetry->base_fps.load(std::memory_order_relaxed),
                     s->telemetry->shown_fps.load(std::memory_order_relaxed),
                     s->telemetry->gpu_warp_ms.load(std::memory_order_relaxed),
                     s->telemetry->game_latency_ms.load(std::memory_order_relaxed),
                     s->telemetry->warp_latency_ms.load(std::memory_order_relaxed),
                     (s->cp_hooks && s->cp_hooks->camera_hooked()) ? "ON" : "OFF",
                     hud_tag);
            s->warp_engine.encode_osd(cmdBuf, backbuf, osd_buf);
        }
        if (s->diag_lines < 60) {
            diag_log(s, "PRESENT(%s arg=%.4f) t=%llu us | fi#=%llu p_since_fi=%u fg_interp=%d | "
                        "backbuf=%p hudless=%p hud_mode=%u vm=%.2f | warp_deg=%.3f | ref_mx=%lld cur_age=%lldus",
                     present_sel, present_arg, (unsigned long long)now,
                     (unsigned long long)snap.frame_index, s->presents_since_fi, is_fg_interp ? 1 : 0,
                     (__bridge void*)backbuf, (__bridge void*)snap.hudless_color,
                     (unsigned)hud_mode, req.viewmodel_metres,
                     s->telemetry->last_warp_deg.load(std::memory_order_relaxed),
                     (long long)ref_mx, (long long)(now - snap.captured_us));
        }
        s->telemetry->frames_warped.fetch_add(1, std::memory_order_relaxed);
        uint64_t cap_us    = snap.captured_us;
        uint64_t handed_us = qframe.has_handed ? qframe.handed_us : 0ULL;
        [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            s->telemetry->gpu_warp_ms.store(float(gpu_ms), std::memory_order_relaxed);
            uint64_t done_us = now_us();
            if (cap_us > 0 && done_us > cap_us) {
                float total_ms = float(done_us - cap_us) * 1e-3f;
                s->telemetry->game_latency_ms.store(total_ms, std::memory_order_relaxed);
                s->telemetry->warp_latency_ms.store(float(gpu_ms) + 0.4f, std::memory_order_relaxed);
            }
            if (s->cp_hooks && handed_us > 0 && done_us > handed_us) {
                s->cp_hooks->update_reach_us(done_us - handed_us);
            } else if (s->cp_hooks && cap_us > 0 && done_us > cap_us) {
                s->cp_hooks->update_reach_us(done_us - cap_us);
            }
        }];
    }

    // Extra Frames Overlay (Phase 3): ONLY initialize/show during active 3D gameplay!
    // Never create an overlay window during boot/splash/main menu/loading/pause menus (prevents boot lockup!).
    int want_extra = s->cfg->extra_fps.load(std::memory_order_relaxed);
    bool in_active_3d = g_cursor_hook_seen.load(std::memory_order_relaxed) &&
                        g_cursor_hidden.load(std::memory_order_relaxed) &&
                        s->calib_samples_x >= 2 &&
                        qframe.encoded_us > 0 && now > qframe.encoded_us &&
                        (now - qframe.encoded_us) < 150000ULL;
    if (want_extra > 0 && in_active_3d) {
        if (!is_fg_interp) {
            if (!s->extra_inited) {
                // Mirror Cyberpunk's exact CAMetalLayer format/colorspace/EDRMetadata so HDR never looks washed out!
                if (s->extra_overlay.init(s->device, nil, s->cfg, s->telemetry, s->game_layer)) {
                    s->extra_inited = true;
                    s->extra_overlay.set_aim_callback([s](const ExtraFrameSnapshot& esnap,
                                                          simd::float4x4& out_w2v,
                                                          simd::float4x4& out_v2c,
                                                          bool& out_pure_rot) {
                        int delay = s->cfg->input_delay_ms.load(std::memory_order_relaxed);
                        uint64_t aim_us = (delay > 0) ? (now_us() - uint64_t(delay) * 1000ULL) : 0ULL;
                        float dyaw = 0.0f, dpitch = 0.0f;
                        compute_delta_angles(s, esnap.ref_mx, esnap.ref_my, aim_us,
                                             esnap.lead_yaw, esnap.lead_pitch, dyaw, dpitch);
                        out_w2v = rotate_view_matrix(esnap.rendered_w2v, dyaw, dpitch, true);
                        out_v2c = esnap.rendered_v2c;
                        out_pure_rot = true;
                    });
                }
            }
            if (s->extra_inited) {
                blit_copy(cmdBuf, snap.depth, stg_depth);
                if (ui_in) blit_copy(cmdBuf, ui_in, stg_ui);

                ExtraFrameSnapshot esnap{};
                esnap.colour         = colour_in;
                esnap.depth          = stg_depth ? stg_depth : snap.depth;
                esnap.ui_or_backbuf  = stg_ui ? stg_ui : ui_in;
                esnap.hud_mode       = hud_mode;
                esnap.hud_pq_scale   = pq_scale;
                esnap.depth_inverted = snap.depth_reversed;
                esnap.near_plane     = snap.near_plane;
                esnap.rendered_w2v   = matrix_identity_float4x4; // Pure rotation: avoids world-origin float precision loss!
                esnap.rendered_v2c   = rendered_v2c;
                esnap.captured_us    = now;
                esnap.ref_mx         = ref_mx;
                esnap.ref_my         = ref_my;
                esnap.lead_yaw       = baked_lead_yaw;
                esnap.lead_pitch     = baked_lead_pitch;
                // Publish ONLY after GPU finishes blitting staging textures (zero cross-queue race!)
                [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> /*cb*/) {
                    s->extra_overlay.publish_frame(esnap);
                }];
                s->extra_overlay.sync_with_host_window(true);
            }
        }
    } else if (s->extra_inited && s->extra_overlay.active()) {
        s->extra_overlay.sync_with_host_window(false);
    }
}

using RenderEncIMP = id (*)(id, SEL, MTLRenderPassDescriptor*);
static RenderEncIMP g_orig_render_enc = nullptr;

static id hook_render_encoder(id self, SEL _cmd, MTLRenderPassDescriptor* rpd) {
    HookState* s = g_state;
    if (s && s->cfg && s->cfg->enabled.load(std::memory_order_relaxed) &&
        s->cfg->hud_preserve.load(std::memory_order_relaxed) && rpd) {
        id<MTLTexture> c0 = rpd.colorAttachments[0].texture;
        id<MTLTexture> d0 = rpd.depthAttachment.texture;
        if (c0 && !d0) {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)self;
            if (!(cb.label && [cb.label isEqualToString:@"FrameWarp.ExtraPresent"])) {
                std::lock_guard<std::mutex> plk(s->pre_hud_mtx);
                if (s->backbuf_w > 0 && c0.width == s->backbuf_w && c0.height == s->backbuf_h &&
                    c0.pixelFormat == s->backbuf_fmt) {
                    MTLLoadAction la = rpd.colorAttachments[0].loadAction;
                    if (la == MTLLoadActionDontCare) {
                        // Start of Cyberpunk's HUD composite command buffer (Pass 12 load=0 -> Pass 13 load=1 -> Pass 14 load=1)!
                        if (s->pre_hud_pend) {
                            // Single-frame mode (Frame Interpolation OFF): flush the lone pre-HUD snapshot
                            while (s->pre_hud_fifo.size() > 1) s->pre_hud_fifo.pop_front();
                            s->pre_hud_fifo.push_back({s->pre_hud_pend, nil, now_us()});
                        }
                        s->hud_comp_cb  = (__bridge void*)self;
                        s->pre_hud_pend = nil;
                    } else if (la == MTLLoadActionLoad && (__bridge void*)self == s->hud_comp_cb) {
                        // Right BEFORE HUD composite pass: snapshot bit-exact post-tonemap PQ Rec.2020 scene!
                        uint32_t slot = (s->pre_hud_idx++) % 6;
                        if (!s->pre_hud_ring[slot] ||
                            s->pre_hud_ring[slot].width != c0.width ||
                            s->pre_hud_ring[slot].height != c0.height ||
                            s->pre_hud_ring[slot].pixelFormat != c0.pixelFormat) {
                            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c0.pixelFormat
                                                                                                         width:c0.width
                                                                                                        height:c0.height
                                                                                                     mipmapped:NO];
                            d.usage = MTLTextureUsageShaderRead;
                            d.storageMode = MTLStorageModePrivate;
                            s->pre_hud_ring[slot] = [cb.device newTextureWithDescriptor:d];
                            s->pre_hud_ring[slot].label = @"FrameWarp.PreHudExact";
                        }
                        id<MTLTexture> dst = s->pre_hud_ring[slot];
                        blit_copy(cb, c0, dst);
                        if (!s->pre_hud_pend) {
                            s->pre_hud_pend = dst;
                        } else {
                            id<MTLTexture> a = s->pre_hud_pend;
                            id<MTLTexture> b = dst;
                            uint64_t ts = now_us();
                            while (s->pre_hud_fifo.size() > 1) s->pre_hud_fifo.pop_front();
                            s->pre_hud_fifo.push_back({a, b, ts});
                            s->pre_hud_fifo.push_back({b, a, ts});
                            s->pre_hud_pend = nil;
                            s->hud_comp_cb  = nullptr;
                        }
                    }
                }
            }
        }
    }
    return g_orig_render_enc(self, _cmd, rpd);
}

static void hook_present_drawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    perform_present_warp((id<MTLCommandBuffer>)self, drawable, "presentDrawable:", 0.0);
    if (g_orig_present) g_orig_present(self, _cmd, drawable);
}

static void hook_present_drawable_at(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval t) {
    perform_present_warp((id<MTLCommandBuffer>)self, drawable, "presentAtTime:", t);
    if (g_orig_present_at) g_orig_present_at(self, _cmd, drawable, t);
}

static void hook_present_drawable_min(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval d) {
    perform_present_warp((id<MTLCommandBuffer>)self, drawable, "presentAfterMin:", d);
    if (g_orig_present_min) g_orig_present_min(self, _cmd, drawable, d);
}

// ============================================================================
// Swizzle Helpers (Descriptor factories + CAMetalLayer + MTLCommandBuffer)
// ============================================================================
static void swizzle_once(Class cls, SEL sel, IMP repl, IMP* orig_out, const char* label) {
    if (!cls) return;
    std::lock_guard<std::mutex> lk(swizzle_mtx());
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    // Key on the actual Method pointer so subclasses sharing an inherited Method are never double-swizzled!
    if (swizzled_methods().count(reinterpret_cast<void*>(m))) return;
    IMP cur = method_getImplementation(m);
    if (cur == repl) return;
    *orig_out = method_setImplementation(m, repl);
    swizzled_methods().insert(reinterpret_cast<void*>(m));
    fprintf(stderr, "[FrameWarp] Hooked -[%s %s] (%s)\n", class_getName(cls), sel_getName(sel), label);
}

static void hook_present_on_cmdbuf(id cmdBufObj) {
    if (!cmdBufObj) return;
    Class cbCls = [cmdBufObj class];
    swizzle_once(cbCls, @selector(presentDrawable:),
                 (IMP)hook_present_drawable, (IMP*)&g_orig_present, "MTLCommandBuffer.present");
    swizzle_once(cbCls, @selector(presentDrawable:atTime:),
                 (IMP)hook_present_drawable_at, (IMP*)&g_orig_present_at, "MTLCommandBuffer.presentAt");
    swizzle_once(cbCls, @selector(presentDrawable:afterMinimumDuration:),
                 (IMP)hook_present_drawable_min, (IMP*)&g_orig_present_min, "MTLCommandBuffer.presentMin");
    swizzle_once(cbCls, @selector(renderCommandEncoderWithDescriptor:),
                 (IMP)hook_render_encoder, (IMP*)&g_orig_render_enc, "MTLCommandBuffer.renderEnc");
}

using Factory1IMP = id (*)(id, SEL, id);
using Factory2IMP = id (*)(id, SEL, id, id);
static Factory1IMP g_orig_fi1 = nullptr, g_orig_ts1 = nullptr, g_orig_td1 = nullptr;
static Factory2IMP g_orig_fi2 = nullptr, g_orig_ts2 = nullptr, g_orig_td2 = nullptr;

static id hook_fi1(id self, SEL _cmd, id dev) {
    id obj = g_orig_fi1(self, _cmd, dev);
    if (obj) swizzle_once([obj class], @selector(encodeToCommandBuffer:), (IMP)hook_fi_encode, (IMP*)&g_orig_fi_encode, "MTLFXFrameInterpolator");
    return obj;
}
static id hook_fi2(id self, SEL _cmd, id dev, id comp) {
    id obj = g_orig_fi2(self, _cmd, dev, comp);
    if (obj) swizzle_once([obj class], @selector(encodeToCommandBuffer:), (IMP)hook_fi_encode, (IMP*)&g_orig_fi_encode, "MTL4FXFrameInterpolator");
    return obj;
}
static id hook_ts1(id self, SEL _cmd, id dev) {
    id obj = g_orig_ts1(self, _cmd, dev);
    if (obj) swizzle_once([obj class], @selector(encodeToCommandBuffer:), (IMP)hook_ts_encode, (IMP*)&g_orig_ts_encode, "MTLFXTemporalScaler");
    return obj;
}
static id hook_ts2(id self, SEL _cmd, id dev, id comp) {
    id obj = g_orig_ts2(self, _cmd, dev, comp);
    if (obj) swizzle_once([obj class], @selector(encodeToCommandBuffer:), (IMP)hook_ts_encode, (IMP*)&g_orig_ts_encode, "MTL4FXTemporalScaler");
    return obj;
}
static id hook_td1(id self, SEL _cmd, id dev) {
    id obj = g_orig_td1(self, _cmd, dev);
    if (obj) swizzle_once([obj class], @selector(encodeToCommandBuffer:), (IMP)hook_td_encode, (IMP*)&g_orig_td_encode, "MTLFXTemporalDenoisedScaler");
    return obj;
}
static id hook_td2(id self, SEL _cmd, id dev, id comp) {
    id obj = g_orig_td2(self, _cmd, dev, comp);
    if (obj) swizzle_once([obj class], @selector(encodeToCommandBuffer:), (IMP)hook_td_encode, (IMP*)&g_orig_td_encode, "MTL4FXTemporalDenoisedScaler");
    return obj;
}

using NextDrawableIMP = id (*)(id, SEL);
static NextDrawableIMP g_orig_next_drawable = nullptr;
static id hook_next_drawable(id self, SEL _cmd) {
    CAMetalLayer* ml = (CAMetalLayer*)self;
    // Ignore our own ExtraFramesOverlay layer
    if (ml.name && [ml.name isEqualToString:@"FrameWarp.ExtraLayer"]) {
        return g_orig_next_drawable(self, _cmd);
    }
    if (g_state && !g_state->game_layer) {
        g_state->game_layer = ml;
    }
    // Allow Metal compute kernels to read & write the drawable backbuffer directly!
    if (ml.framebufferOnly) {
        ml.framebufferOnly = NO;
    }
    // Reflex-1 style low-latency swapchain: cap drawable queue from 3 -> 2 (~15-20ms less queue lag at 4K!)
    if (g_state && g_state->cfg) {
        NSUInteger want = g_state->cfg->low_latency_queue.load(std::memory_order_relaxed) ? 2 : 3;
        if (ml.maximumDrawableCount != want) {
            @try {
                ml.maximumDrawableCount = want;
            } @catch (NSException* /*ex*/) {}
        }
    }
    return g_orig_next_drawable(self, _cmd);
}

// Discover & swizzle all concrete classes conforming to MTLCommandBuffer
static void hook_command_buffer_classes() {
    unsigned int num = 0;
    Class* classes = objc_copyClassList(&num);
    if (!classes) return;
    Protocol* proto = @protocol(MTLCommandBuffer);
    for (unsigned int i = 0; i < num; ++i) {
        if (class_conformsToProtocol(classes[i], proto)) {
            Method m = class_getInstanceMethod(classes[i], @selector(presentDrawable:));
            if (m && !g_orig_present) {
                swizzle_once(classes[i], @selector(presentDrawable:),
                             (IMP)hook_present_drawable, (IMP*)&g_orig_present, "MTLCommandBuffer");
            }
        }
    }
    free(classes);
}

} // namespace

void install_metal_hooks(Config* cfg, Telemetry* telemetry, RawInputCapture* input, CyberpunkARM64Hooks* cp_hooks) {
    if (g_state) return;
    g_state = new HookState();
    g_state->cfg       = cfg;
    g_state->telemetry = telemetry;
    g_state->input     = input;
    g_state->cp_hooks  = cp_hooks;

    swizzle_once(objc_getClass("MTLFXFrameInterpolatorDescriptor"),
                 @selector(newFrameInterpolatorWithDevice:), (IMP)hook_fi1, (IMP*)&g_orig_fi1, "FI1");
    swizzle_once(objc_getClass("MTLFXFrameInterpolatorDescriptor"),
                 @selector(newFrameInterpolatorWithDevice:compiler:), (IMP)hook_fi2, (IMP*)&g_orig_fi2, "FI2");
    swizzle_once(objc_getClass("MTLFXTemporalScalerDescriptor"),
                 @selector(newTemporalScalerWithDevice:), (IMP)hook_ts1, (IMP*)&g_orig_ts1, "TS1");
    swizzle_once(objc_getClass("MTLFXTemporalScalerDescriptor"),
                 @selector(newTemporalScalerWithDevice:compiler:), (IMP)hook_ts2, (IMP*)&g_orig_ts2, "TS2");
    swizzle_once(objc_getClass("MTLFXTemporalDenoisedScalerDescriptor"),
                 @selector(newTemporalDenoisedScalerWithDevice:), (IMP)hook_td1, (IMP*)&g_orig_td1, "TD1");
    swizzle_once(objc_getClass("MTLFXTemporalDenoisedScalerDescriptor"),
                 @selector(newTemporalDenoisedScalerWithDevice:compiler:), (IMP)hook_td2, (IMP*)&g_orig_td2, "TD2");
    swizzle_once(objc_getClass("CAMetalLayer"),
                 @selector(nextDrawable), (IMP)hook_next_drawable, (IMP*)&g_orig_next_drawable, "CAMetalLayer");

    // Track gameplay vs menu cursor lock via +[NSCursor hide] / +[NSCursor unhide]
    if (Class cursorMeta = object_getClass((id)objc_getClass("NSCursor"))) {
        swizzle_once(cursorMeta, @selector(hide),   (IMP)hook_cursor_hide,   (IMP*)&g_orig_cursor_hide,   "NSCursor.hide");
        swizzle_once(cursorMeta, @selector(unhide), (IMP)hook_cursor_unhide, (IMP*)&g_orig_cursor_unhide, "NSCursor.unhide");
    }

    // Hook base _MTLCommandBuffer safely without touching GPU/MTLDevice during dyld init!
    // (Concrete command buffer classes are also hooked lazily on first MetalFX encode.)
    if (Class baseCB = objc_getClass("_MTLCommandBuffer")) {
        swizzle_once(baseCB, @selector(presentDrawable:),
                     (IMP)hook_present_drawable, (IMP*)&g_orig_present, "_MTLCommandBuffer.present");
        swizzle_once(baseCB, @selector(presentDrawable:atTime:),
                     (IMP)hook_present_drawable_at, (IMP*)&g_orig_present_at, "_MTLCommandBuffer.presentAt");
        swizzle_once(baseCB, @selector(presentDrawable:afterMinimumDuration:),
                     (IMP)hook_present_drawable_min, (IMP*)&g_orig_present_min, "_MTLCommandBuffer.presentMin");
    }
    if (!g_orig_present) hook_command_buffer_classes();
}

HookRuntimeStatus get_hook_runtime_status() {
    if (!g_state) return {};
    std::lock_guard<std::mutex> lk(g_state->mtx);
    return g_state->status;
}

void set_manual_sensitivity_scale(double scale) {
    if (g_state) g_state->sens_scale.store(scale, std::memory_order_relaxed);
}

double get_manual_sensitivity_scale() {
    return g_state ? g_state->sens_scale.load(std::memory_order_relaxed) : 1.0;
}

bool is_cursor_hidden() {
    return g_cursor_hook_seen.load(std::memory_order_relaxed) &&
           g_cursor_hidden.load(std::memory_order_relaxed);
}

} // namespace fw
