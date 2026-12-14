#import "dylib/metal_hooks.h"
#import "core/camera_math.h"
#import "core/extra_frames.h"
#import "core/late_latch.h"
#import "core/warp_engine.h"

#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <dlfcn.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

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
    double           handed_mx       = 0.0;
    double           handed_my       = 0.0;
    uint64_t         handed_us       = 0;
    double           lead_yaw        = 0.0;
    double           lead_pitch      = 0.0;
    // Exact unwrapped world-Z-up drawn camera angles & Axes (integrated directly from w2v / frame+0x340!).
    // Completely eliminates multi-threaded look_turn read_mx jitter, pitch holonomy drift, and horizon roll!
    bool             has_drawn_angles      = false;
    uint64_t         drawn_epoch           = 0;
    double           drawn_yaw             = 0.0;
    double           drawn_pitch           = 0.0;
    double           real_drawn_yaw        = 0.0;
    double           real_drawn_pitch      = 0.0;
    bool             has_drawn_axes        = false;
    Axes             drawn_axes{};
    Axes             real_drawn_axes{};
    // Paired real(N) camera + GPU duplicate-frame diff buffer: if Apple MetalFX optical flow
    // aborts on a fast pan (>9 deg/frame) and duplicates real(N) into outputTexture,
    // q_interp automatically switches from 50% midpoint to real(N)'s exact camera (zero -50px teleports!).
    id<MTLBuffer>    dup_diff_buf    = nil;
    bool             has_real_handed = false;
    double           real_handed_mx  = 0.0;
    double           real_handed_my  = 0.0;
    uint64_t         real_cam_time_us= 0;
    double           real_lead_yaw   = 0.0;
    double           real_lead_pitch = 0.0;
};

struct BurstFrameMeta {
    uint32_t idx            = 0;
    uint64_t present_us     = 0;
    uint64_t late_us        = 0;
    uint64_t fi_num         = 0;
    bool     is_interp      = false;
    bool     has_da         = false;
    int64_t  gpu_age_us     = 0;
    float    warp_deg       = 0.0f;
    float    dyaw_deg       = 0.0f;
    float    dpitch_deg     = 0.0f;
    double   ref_mx         = 0.0;
    double   ref_my         = 0.0;
    double   cur_mx         = 0.0;
    double   cur_my         = 0.0;
    double   lead_yaw_deg   = 0.0;
    double   lead_pitch_deg = 0.0;
    double   calib_x        = 0.0;
    double   calib_y        = 0.0;
    uint32_t hud_mode       = 0;
    int64_t  raw_mx         = 0;
    int64_t  raw_my         = 0;
    double   cum_said_x     = 0.0;
    double   cum_yaw_deg    = 0.0;
    int      fi_dup         = 0;
    float    fi_diff        = -1.0f;
    double   pitch_deg      = 0.0;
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
    double               frozen_mouse_x = 0.0;
    double               frozen_mouse_y = 0.0;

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
    static constexpr uint32_t kDupSlots = 8;
    id<MTLTexture>       fi_color_copy[kStagingSlots]  = {};
    id<MTLTexture>       fi_interp_copy[kStagingSlots] = {};
    id<MTLTexture>       fi_depth_copy[kStagingSlots]  = {};
    id<MTLBuffer>        fi_dup_buf[kDupSlots]         = {};
    uint32_t             fi_copy_idx      = 0;
    uint32_t             fi_dup_idx       = 0;

    // Present FPS / cadence tracking
    uint64_t             present_window_us = 0;
    uint64_t             present_count     = 0;
    uint64_t             fi_window_us      = 0;
    uint64_t             fi_count          = 0;
    uint64_t             last_fi_us        = 0;
    uint64_t             present_serial    = 0;
    uint32_t             presents_since_fi = 0;

    // Exact FIFO queue matching MetalFX encodes -> presentDrawable: calls.
    // Verified via 90 FPS burst phase-correlation (R^2 = 0.9938): Cyberpunk's MetalFX Frame
    // Interpolation pacer buffers 1 full base frame (2 presents) behind FI_ENC(N), so the
    // two presentDrawable: calls after FI_ENC(N) always present [interp(N-2->N-1), real(N-1)]!
    std::deque<QueuedPresent> present_fifo;
    bool                      has_pending_fi = false;
    QueuedPresent             pending_fi_interp{};
    QueuedPresent             pending_fi_real{};
    bool                      has_last_popped = false;
    QueuedPresent             last_popped_qframe{};

    // Exact world-Z-up drawn camera tracker (works identically for FI=ON & FI=OFF 1:1!)
    // Uses exact world-Z yaw + exact elevation asin(fwd.z) (ZERO holonomy drift, ZERO cos(pitch) shrink!)
    // and epoch-tagged atomic snapshots so resets/menus can NEVER mismatch buffered FIFO frames!
    bool                      drawn_track_valid = false;
    uint64_t                  drawn_epoch       = 0;
    Axes                      prev_drawn_axes{};
    double                    prev_world_yaw    = 0.0;
    double                    cum_drawn_yaw     = 0.0;
    double                    cum_drawn_pitch   = 0.0;
    double                    prev_drawn_yaw    = 0.0;
    double                    prev_drawn_pitch  = 0.0;
    double                    smooth_off_yaw    = 0.0;
    double                    smooth_off_pitch  = 0.0;
    double                    track_rpc_x       = 0.0;
    double                    track_rpc_y       = 0.0;
    uint64_t                  drawn_track_us    = 0;
    uint64_t                  last_ts_da_seq    = 0;
    std::mutex                live_track_mtx;
    double                    live_off_yaw      = 0.0;
    double                    live_off_pitch    = 0.0;
    double                    live_rpc_x        = 0.0;
    double                    live_rpc_y        = 0.0;
    uint64_t                  live_drawn_epoch  = 0;

    // Dynamic 1:1 FG aim spacing (eliminates 2:1 GPU wake judder: 7.5ms interp vs 15ms real -> 11.25ms / 11.25ms!)
    std::atomic<uint64_t>     fg_last_real_wake_us{0};
    std::atomic<uint64_t>     fg_last_interp_wake_us{0};
    std::atomic<uint64_t>     fg_base_period_us{22000};
    std::atomic<uint64_t>     fg_real_spacing_us{0};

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
    // Separate full-res transparent UI render target (Cyberpunk 3456x2160 RGBA8Unorm_sRGB, load=Clear, depth=nil!)
    // Gives a 100% HDR10-exact alpha mask (0.0 on all 3D world pixels, >0 on all HUD elements)!
    id<MTLTexture>       captured_ui_tex = nil;
    DrawAheadState       prev_handed{};
    double               prev_calib_lead_yaw   = 0.0;
    double               prev_calib_lead_pitch = 0.0;

    // 90 FPS GPU Side-by-Side (PRE-WARP | POST-WARP) Diagnostic Burst Recorder
    static constexpr uint32_t kBurstCount = 16;
    static constexpr uint32_t kBurstW     = 1280;
    static constexpr uint32_t kBurstH     = 400;
    std::atomic<int>     burst_state{0};   // 0=idle, 1=armed/recording, 2=writing
    std::atomic<bool>    burst_auto_arm{false};
    std::atomic<uint32_t> burst_auto_count{0};
    std::atomic<uint64_t> burst_last_auto_us{0};
    std::atomic<uint32_t> burst_captured{0};
    std::atomic<uint64_t> burst_saved_us{0};
    id<MTLTexture>       burst_tex[kBurstCount] = {};
    std::shared_ptr<BurstFrameMeta> burst_meta[kBurstCount];
    std::string          burst_label;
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
    bool ui_ok = (!uiRef || (s->staging_ui[0] && s->staging_ui[0].width == uiRef.width &&
                             s->staging_ui[0].height == uiRef.height &&
                             s->staging_ui[0].pixelFormat == uiRef.pixelFormat));
    if (s->stg_w == w && s->stg_h == h && s->stg_fmt == colorFmt && s->staging_color[0] &&
        (!depthRef || s->staging_depth[0]) && ui_ok) {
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

static std::string default_snaps_dir() {
    if (const char* env = getenv("FRAMEWARP_SNAP_DIR"); env && *env) return env;
    Dl_info di{};
    if (dladdr((const void*)&default_snaps_dir, &di) && di.dli_fname) {
        NSString* dir    = [[NSString stringWithUTF8String:di.dli_fname] stringByDeletingLastPathComponent];
        NSString* parent = [dir stringByDeletingLastPathComponent];
        return std::string([[parent stringByAppendingPathComponent:@"test_results/snaps"] UTF8String]);
    }
    return "/tmp/macos_framewarp_snaps";
}

static bool write_rgba8_png(const uint8_t* rgba, uint32_t w, uint32_t h, NSString* path) {
    if (!rgba || !w || !h || !path) return false;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    uint32_t bmInfo = uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrder32Big);
    CGContextRef ctx = CGBitmapContextCreate((void*)rgba, w, h, 8, w * 4, cs, bmInfo);
    CGImageRef img = ctx ? CGBitmapContextCreateImage(ctx) : nullptr;
    bool ok = false;
    if (img) {
        NSURL* url = [NSURL fileURLWithPath:path];
        CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                                                                     CFSTR("public.png"),
                                                                     1, nullptr);
        if (dest) {
            CGImageDestinationAddImage(dest, img, nullptr);
            ok = CGImageDestinationFinalize(dest);
            CFRelease(dest);
        }
        CGImageRelease(img);
    }
    if (ctx) CGContextRelease(ctx);
    if (cs)  CGColorSpaceRelease(cs);
    return ok;
}

static void save_burst_async(HookState* s) {
    if (!s) return;
    // Copy textures + metadata handles so GPU ring isn't mutated during async disk write
    std::vector<id<MTLTexture>> texs(HookState::kBurstCount);
    std::vector<std::shared_ptr<BurstFrameMeta>> metas(HookState::kBurstCount);
    std::string custom_label;
    {
        std::lock_guard<std::mutex> lk(s->mtx);
        custom_label = s->burst_label;
        s->burst_label.clear();
    }
    for (uint32_t i = 0; i < HookState::kBurstCount; ++i) {
        texs[i]  = s->burst_tex[i];
        metas[i] = s->burst_meta[i];
    }

    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_LOW, 0), ^{
        @autoreleasepool {
            std::string dir_name;
            if (!custom_label.empty()) {
                for (char c : custom_label) {
                    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-') {
                        dir_name.push_back(c);
                    }
                }
            }
            if (dir_name.empty()) {
                time_t tt = time(nullptr);
                struct tm tm_now{};
                localtime_r(&tt, &tm_now);
                char stamp[32];
                strftime(stamp, sizeof(stamp), "burst_%Y%m%d_%H%M%S", &tm_now);
                dir_name = stamp;
            }

            NSString* baseDir = [NSString stringWithUTF8String:default_snaps_dir().c_str()];
            NSString* outDir  = [baseDir stringByAppendingPathComponent:[NSString stringWithUTF8String:dir_name.c_str()]];
            [[NSFileManager defaultManager] createDirectoryAtPath:outDir
                                      withIntermediateDirectories:YES
                                                       attributes:nil
                                                            error:nil];

            constexpr uint32_t W = HookState::kBurstW;
            constexpr uint32_t H = HookState::kBurstH;
            constexpr uint32_t N = HookState::kBurstCount;
            std::vector<uint8_t> rgba(W * H * 4);

            // Build a compact 2x8 contact sheet (each cell half-size: 640x200 -> 1280x1600 total)
            constexpr uint32_t cw = W / 2;
            constexpr uint32_t ch = H / 2;
            constexpr uint32_t sheet_w = cw * 2;
            constexpr uint32_t sheet_h = ch * 8;
            std::vector<uint8_t> sheet(sheet_w * sheet_h * 4, 255);

            NSString* csvPath = [outDir stringByAppendingPathComponent:@"burst_metrics.csv"];
            FILE* csv = fopen([csvPath UTF8String], "w");
            if (csv) {
                fprintf(csv, "idx,present_us,dt_ms,fi_num,interp,da,gpu_age_ms,warp_deg,dyaw_deg,dpitch_deg,"
                             "ref_mx,ref_my,cur_mx,cur_my,lead_yaw_deg,lead_pitch_deg,calib_x,calib_y,hud_mode,"
                             "raw_mx,raw_my,cum_said_x,cum_yaw_deg,fi_dup,fi_diff,pitch_deg\n");
            }

            uint64_t prev_t = 0;
            for (uint32_t i = 0; i < N; ++i) {
                id<MTLTexture> t = texs[i];
                if (t) {
                    [t getBytes:rgba.data()
                    bytesPerRow:W * 4
                     fromRegion:MTLRegionMake2D(0, 0, W, H)
                    mipmapLevel:0];
                    NSString* fp = [outDir stringByAppendingPathComponent:
                                    [NSString stringWithFormat:@"frame_%02u.png", i]];
                    write_rgba8_png(rgba.data(), W, H, fp);

                    // Box-downsample 2x2 into contact sheet slot (col = i%2, row = i/2)
                    uint32_t col = i % 2;
                    uint32_t row = i / 2;
                    for (uint32_t y = 0; y < ch; ++y) {
                        for (uint32_t x = 0; x < cw; ++x) {
                            const uint8_t* p00 = &rgba[((y * 2) * W + (x * 2)) * 4];
                            const uint8_t* p10 = &rgba[((y * 2) * W + (x * 2 + 1)) * 4];
                            const uint8_t* p01 = &rgba[((y * 2 + 1) * W + (x * 2)) * 4];
                            const uint8_t* p11 = &rgba[((y * 2 + 1) * W + (x * 2 + 1)) * 4];
                            uint8_t* dst = &sheet[((row * ch + y) * sheet_w + (col * cw + x)) * 4];
                            for (int c = 0; c < 3; ++c) {
                                dst[c] = uint8_t((int(p00[c]) + int(p10[c]) + int(p01[c]) + int(p11[c])) >> 2);
                            }
                            dst[3] = 255;
                        }
                    }
                }
                if (csv && metas[i]) {
                    const BurstFrameMeta& m = *metas[i];
                    double dt_ms = (prev_t > 0 && m.present_us > prev_t) ? (double(m.present_us - prev_t) * 1e-3) : 0.0;
                    prev_t = m.present_us;
                    fprintf(csv, "%u,%llu,%.3f,%llu,%d,%d,%.3f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.6f,%.6f,%u,%lld,%lld,%.3f,%.4f,%d,%.5f,%.3f\n",
                            i, (unsigned long long)m.present_us, dt_ms, (unsigned long long)m.fi_num,
                            m.is_interp ? 1 : 0, m.has_da ? 1 : 0,
                            double(m.gpu_age_us) * 1e-3, m.warp_deg, m.dyaw_deg, m.dpitch_deg,
                            m.ref_mx, m.ref_my, m.cur_mx, m.cur_my,
                            m.lead_yaw_deg, m.lead_pitch_deg, m.calib_x, m.calib_y, m.hud_mode,
                            (long long)m.raw_mx, (long long)m.raw_my, m.cum_said_x, m.cum_yaw_deg,
                            m.fi_dup, m.fi_diff, m.pitch_deg);
                }
            }
            if (csv) fclose(csv);

            NSString* sheetPath = [outDir stringByAppendingPathComponent:@"contact_sheet.png"];
            write_rgba8_png(sheet.data(), sheet_w, sheet_h, sheetPath);
            fprintf(stderr, "[FrameWarp] Saved 16-frame 90 FPS burst (PRE|POST + contact_sheet.png + burst_metrics.csv) -> %s\n",
                    [outDir UTF8String]);
            // Atomic completion marker for fw_autotest synchronization
            if (FILE* f = fopen("/tmp/fw_last_burst.tmp", "w")) {
                fprintf(f, "%s\n", [outDir UTF8String]);
                fclose(f);
                rename("/tmp/fw_last_burst.tmp", "/tmp/fw_last_burst.txt");
            }
            s->burst_saved_us.store(now_us(), std::memory_order_relaxed);
            s->burst_state.store(0, std::memory_order_release);
        }
    });
}

// Integrates exact rendered world-Z-up camera orientation from Cyberpunk's camera Axes (w2v or frame+0x340)
// and maintains an ultra-smooth, epoch-tagged mouse-to-world compass offset (live_off_yaw/pitch).
// Because world yaw is unwrapped around world +Z and pitch is exact asin(fwd.z), there is ZERO spherical
// holonomy pitch drift, ZERO cos(pitch) shrink, and ZERO stale-menu snap across pause/alt-tab!
static bool track_drawn_camera(HookState* s, const Axes& drawn_axes,
                               double lead_yaw, double lead_pitch,
                               double obs_mx, double obs_my, uint64_t now)
{
    double rpc_x = s->status.calib_rad_per_count_x;
    double rpc_y = s->status.calib_rad_per_count_y;
    if (std::fabs(rpc_x) < 1e-6) return false;
    if (std::fabs(rpc_y) < 1e-6) rpc_y = rpc_x;

    // Never allow stale pre-menu read_mx/my when the mouse is idle (>80ms without movement)!
    double cur_x = 0.0, cur_y = 0.0;
    uint64_t last_m_us = 0;
    s->input->latest_mouse_f(cur_x, cur_y, &last_m_us);
    bool idle = (last_m_us == 0 || (now > last_m_us && (now - last_m_us) > 80000ULL));
    if (idle) {
        obs_mx = cur_x;
        obs_my = cur_y;
    }

    double wy = 0.0, wp = 0.0;
    extract_world_zup_angles(drawn_axes, wy, wp);

    // Preserve continuity of (smooth_off + obs_mx * rpc) whenever rpc refines slightly
    if (s->drawn_track_valid && std::fabs(s->track_rpc_x) > 1e-6 &&
        (std::fabs(rpc_x - s->track_rpc_x) > 1e-9 || std::fabs(rpc_y - s->track_rpc_y) > 1e-9)) {
        s->smooth_off_yaw   -= obs_mx * (rpc_x - s->track_rpc_x);
        s->smooth_off_pitch -= obs_my * (rpc_y - s->track_rpc_y);
    }
    s->track_rpc_x = rpc_x;
    s->track_rpc_y = rpc_y;

    bool reset = (!s->drawn_track_valid || (now > s->drawn_track_us && (now - s->drawn_track_us) > 250000ULL));
    if (reset) {
        // On reset (startup / pause-menu return / FI toggle), ALWAYS seed smooth_off from LIVE cur_x/cur_y,
        // NEVER from historical mouse_at_time_f(now - 20ms) which may still be inside the pause menu!
        // Fixes the -6.51 deg initial pitch ghost offset observed in burst_20261214_040141 after toggling FI.
        obs_mx = cur_x;
        obs_my = cur_y;
        s->drawn_epoch++;
        s->prev_drawn_axes   = drawn_axes;
        s->prev_world_yaw    = wy;
        s->cum_drawn_yaw     = 0.0;
        s->cum_drawn_pitch   = wp;
        s->prev_drawn_yaw    = 0.0;
        s->prev_drawn_pitch  = wp;
        s->smooth_off_yaw    = s->cum_drawn_yaw   - lead_yaw   - obs_mx * rpc_x;
        s->smooth_off_pitch  = s->cum_drawn_pitch - lead_pitch - obs_my * rpc_y;
        s->drawn_track_valid = true;
        s->drawn_track_us    = now;
    } else {
        double dy = unwrap_angle_delta(s->prev_world_yaw, wy);
        double dp = wp - s->cum_drawn_pitch;
        s->prev_world_yaw = wy;
        if (std::fabs(dy) > 0.65 || std::fabs(dp) > 0.65) {
            // Cutscene / fast-travel camera cut -> snap cleanly on a new epoch so old FIFO frames never snap!
            s->drawn_epoch++;
            s->prev_drawn_axes  = drawn_axes;
            s->cum_drawn_yaw    = 0.0;
            s->cum_drawn_pitch  = wp;
            s->prev_drawn_yaw   = 0.0;
            s->prev_drawn_pitch = wp;
            s->smooth_off_yaw   = s->cum_drawn_yaw   - lead_yaw   - obs_mx * rpc_x;
            s->smooth_off_pitch = s->cum_drawn_pitch - lead_pitch - obs_my * rpc_y;
        } else {
            s->prev_drawn_yaw   = s->cum_drawn_yaw;
            s->prev_drawn_pitch = s->cum_drawn_pitch;
            s->cum_drawn_yaw   += dy;
            s->cum_drawn_pitch  = wp; // Exact world elevation: ZERO integration drift ever!

            double own_y     = s->cum_drawn_yaw   - lead_yaw;
            double own_p     = s->cum_drawn_pitch - lead_pitch;
            double obs_off_y = own_y - obs_mx * rpc_x;
            double obs_off_p = own_p - obs_my * rpc_y;

            double err_y = obs_off_y - s->smooth_off_yaw;
            double err_p = obs_off_p - s->smooth_off_pitch;
            if (std::fabs(err_y) > 0.35 || std::fabs(err_p) > 0.35) {
                s->drawn_epoch++;
                s->smooth_off_yaw   = obs_off_y;
                s->smooth_off_pitch = obs_off_p;
            } else {
                // Settle swiftly to literal 0.00 deg when idle (alpha=0.35); stay rock-solid (alpha=0.05) during motion.
                double alpha = idle ? 0.35 : 0.05;
                s->smooth_off_yaw   += err_y * alpha;
                s->smooth_off_pitch += err_p * alpha;
            }
        }
        s->drawn_track_us = now;
    }

    {
        std::lock_guard<std::mutex> tlk(s->live_track_mtx);
        s->live_off_yaw     = s->smooth_off_yaw;
        s->live_off_pitch   = s->smooth_off_pitch;
        s->live_rpc_x       = rpc_x;
        s->live_rpc_y       = rpc_y;
        s->live_drawn_epoch = s->drawn_epoch;
    }
    return true;
}

// Compute latest yaw/pitch radians from mouse delta since `ref_x, ref_y` (full sub-pixel double precision!),
// subtracting any per-frame Phase 4 Draw Ahead lead already baked into the rendered frame.
static void compute_delta_angles(HookState* s, double ref_x, double ref_y, uint64_t aim_time_us,
                                 double baked_lead_yaw, double baked_lead_pitch,
                                 float& out_dyaw, float& out_dpitch,
                                 double* out_cur_x = nullptr, double* out_cur_y = nullptr)
{
    double cur_x = 0.0, cur_y = 0.0;
    if (aim_time_us > 0) {
        s->input->mouse_at_time_f(aim_time_us, cur_x, cur_y);
    } else {
        s->input->latest_mouse_f(cur_x, cur_y);
    }
    if (out_cur_x) *out_cur_x = cur_x;
    if (out_cur_y) *out_cur_y = cur_y;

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
    double dx = cur_x - ref_x;
    double dy = cur_y - ref_y;

    // Clamp max single-frame warp to +/- 55 deg yaw / +/- 35 deg pitch during normal play
    // (prevents rubber-wall clip even on extreme 420 deg/s instant whip reversals!) or +/- 65 deg when Frozen.
    bool frozen = s->cfg && s->cfg->freeze_frame.load(std::memory_order_relaxed);
    double max_yaw   = frozen ? 1.15 : 0.96;
    double max_pitch = frozen ? 0.90 : 0.61;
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
    id<MTLTexture> post_real_dst   = nil;
    id<MTLBuffer>  post_dup_buf    = nil;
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
                post_real_dst   = ownedColor;
                uint32_t dslot  = (s->fi_dup_idx++) % HookState::kDupSlots;
                if (!s->fi_dup_buf[dslot]) {
                    s->fi_dup_buf[dslot] = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    s->fi_dup_buf[dslot].label = [NSString stringWithFormat:@"FrameWarp.FiDup.%u", dslot];
                }
                if (s->fi_dup_buf[dslot]) {
                    *(float*)s->fi_dup_buf[dslot].contents = 1.0f; // Default: not duplicate until GPU writes diff
                    post_dup_buf = s->fi_dup_buf[dslot];
                }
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
                extract_world_zup_delta(s->calib_prev_w2v, w2v, dyaw, dpitch);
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
                        // Fine 1 ms lag search in [6..40 ms] + unbiased Deming slope (zero OLS attenuation!).
                        // Eliminates +/- 6 ms lag jitter & 15% sensitivity drift that caused subtle camera bouncing!
                        double best_score = -1.0;
                        uint64_t best_lag = s->measured_lag_us;
                        double best_sx = s->status.calib_rad_per_count_x;
                        double best_sy = s->status.calib_rad_per_count_y;
                        double best_r2x = 0.0, best_r2y = 0.0;
                        bool   solved_x = false, solved_y = false;

                        for (uint64_t lag_ms = 6; lag_ms <= 40; lag_ms += 1) {
                            uint64_t lag = lag_ms * 1000ULL;
                            double s_xx = 0, s_xy = 0, s_yy = 0;
                            double p_xx = 0, p_xy = 0, p_yy = 0;
                            int nx_active = 0, ny_active = 0;
                            for (const auto& cs : s->calib_hist) {
                                if (cs.prev_fi_us <= lag) continue;
                                double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
                                s->input->mouse_at_time_f(cs.prev_fi_us - lag, x0, y0);
                                s->input->mouse_at_time_f(cs.fi_us      - lag, x1, y1);
                                double dx = x1 - x0;
                                double dy = y1 - y0;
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
                            // Sanity-bound Deming slope against Cyberpunk's exact look_turn sensitivity when available
                            // (prevents low-motion startup noise from locking onto -0.003717 instead of -0.00227!).
                            double lt_ref_x = 0.0;
                            if (s->cp_hooks && s->cp_hooks->look_hooked()) {
                                LookTelemetry lt = s->cp_hooks->latest_look();
                                if (lt.mouse_turns_view && std::fabs(lt.rad_per_count_x) > 1e-5) {
                                    lt_ref_x = lt.rad_per_count_x;
                                }
                            }
                            double min_r2_x = (s->calib_samples_x == 0) ? 0.94 : 0.85;
                            double min_sxx  = (s->calib_samples_x == 0) ? 350.0 : 100.0;
                            if (nx_active >= 6 && s_xx >= min_sxx && s_yy >= 1e-4 && s_xy < 0.0) {
                                r2x = (s_xy * s_xy) / (s_xx * s_yy);
                                // Unbiased geometric-mean (Deming) slope removes timing-jitter attenuation!
                                sx  = -std::sqrt(s_yy / s_xx);
                                bool in_bounds = (sx <= -0.0003 && sx >= -0.015);
                                if (lt_ref_x < -1e-5) {
                                    in_bounds = in_bounds && (sx >= lt_ref_x * 1.35 && sx <= lt_ref_x * 0.65);
                                }
                                if (r2x >= min_r2_x && in_bounds) {
                                    score += r2x * r2x * s_yy;
                                    okx = true;
                                }
                            }
                            if (ny_active >= 6 && p_xx >= 100.0 && p_yy >= 1e-4 && std::fabs(p_xy) > 1e-9) {
                                r2y = (p_xy * p_xy) / (p_xx * p_yy);
                                sy  = (p_xy < 0.0 ? -1.0 : 1.0) * std::sqrt(p_yy / p_xx);
                                if (r2y >= 0.85 && std::fabs(sy) >= 0.0003 && std::fabs(sy) <= 0.015) {
                                    score += r2y * r2y * p_yy;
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
                            // Smooth lag heavily (15/16) so ref_mx NEVER jumps +/- 6ms frame-to-frame!
                            if (s->calib_samples_x == 0 && s->calib_samples_y == 0) {
                                s->measured_lag_us = best_lag;
                            } else {
                                s->measured_lag_us = (s->measured_lag_us * 15 + best_lag) / 16;
                            }
                            if (solved_x) {
                                if (s->calib_samples_x == 0) {
                                    s->status.calib_rad_per_count_x = best_sx;
                                    // Seed vertical sensitivity from X immediately so diagonal pans never lag pitch!
                                    if (s->calib_samples_y == 0) s->status.calib_rad_per_count_y = best_sx;
                                } else if (best_r2x >= 0.92) {
                                    s->status.calib_rad_per_count_x = s->status.calib_rad_per_count_x * 0.92 + best_sx * 0.08;
                                    if (s->calib_samples_y == 0) s->status.calib_rad_per_count_y = s->status.calib_rad_per_count_x;
                                }
                                s->calib_r2_x = best_r2x;
                                s->calib_samples_x++;
                            }
                            if (solved_y) {
                                if (s->calib_samples_y == 0) {
                                    s->status.calib_rad_per_count_y = best_sy;
                                    if (s->calib_samples_x == 0) s->status.calib_rad_per_count_x = best_sy;
                                } else if (best_r2y >= 0.92) {
                                    s->status.calib_rad_per_count_y = s->status.calib_rad_per_count_y * 0.92 + best_sy * 0.08;
                                }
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
            // Average prev_handed with cur_da across any continuous gameplay span (<250ms apart,
            // preventing hiccups like 85ms from dropping lead_yaw to 0.00 and causing a 50px spike!).
            // Also attach paired real(N) camera + dup_diff_buf so if MetalFX optical flow aborts and
            // copies real(N) into outputTexture, perform_present_warp uses real(N)'s exact camera!
            q_interp.dup_diff_buf     = post_dup_buf;
            q_interp.real_cam_time_us = real_cam_t;
            if (matched_da) {
                q_interp.has_real_handed = true;
                q_interp.real_handed_mx  = cur_da.read_mx;
                q_interp.real_handed_my  = cur_da.read_my;
                q_interp.real_lead_yaw   = cur_da.lead_yaw;
                q_interp.real_lead_pitch = cur_da.lead_pitch;
                if (s->prev_handed.valid &&
                    cur_da.handed_us > s->prev_handed.handed_us &&
                    (cur_da.handed_us - s->prev_handed.handed_us) < 250000ULL) {
                    q_interp.has_handed = true;
                    q_interp.handed_mx  = 0.5 * (s->prev_handed.read_mx + cur_da.read_mx);
                    q_interp.handed_my  = 0.5 * (s->prev_handed.read_my + cur_da.read_my);
                    q_interp.handed_us  = (s->prev_handed.handed_us + cur_da.handed_us) / 2;
                    q_interp.lead_yaw   = 0.5 * (s->prev_handed.lead_yaw + cur_da.lead_yaw);
                    q_interp.lead_pitch = 0.5 * (s->prev_handed.lead_pitch + cur_da.lead_pitch);
                } else {
                    // Safe fallback on first frame after pause/hitch: keep cur_da instead of dropping lead to 0!
                    q_interp.has_handed = true;
                    q_interp.handed_mx  = cur_da.read_mx;
                    q_interp.handed_my  = cur_da.read_my;
                    q_interp.handed_us  = cur_da.handed_us;
                    q_interp.lead_yaw   = cur_da.lead_yaw;
                    q_interp.lead_pitch = cur_da.lead_pitch;
                }
            }

            QueuedPresent q_real = q_interp;
            q_real.hudless_color     = ownedColor;
            q_real.alt_hudless_color = ownedInterp;
            q_real.is_interp         = false;
            q_real.dup_diff_buf      = nil;
            q_real.cam_time_us       = real_cam_t;
            if (matched_da) {
                q_real.has_handed = true;
                q_real.handed_mx  = cur_da.read_mx;
                q_real.handed_my  = cur_da.read_my;
                q_real.handed_us  = cur_da.handed_us;
                q_real.lead_yaw   = cur_da.lead_yaw;
                q_real.lead_pitch = cur_da.lead_pitch;
                s->prev_handed    = cur_da;
            }

            // Reset pipeline delay staging after pauses / loading screens (>150ms gap)
            if (s->last_fi_us > 0 && now > s->last_fi_us && (now - s->last_fi_us) > 150000ULL) {
                s->has_pending_fi = false;
                s->present_fifo.clear();
                s->drawn_track_valid = false;
            }

            // Integrate exact rendered world-Z-up camera orientation directly from Cyberpunk's w2v matrix!
            double fi_obs_mx = 0.0, fi_obs_my = 0.0;
            if (matched_da) {
                fi_obs_mx = cur_da.read_mx;
                fi_obs_my = cur_da.read_my;
            } else {
                s->input->mouse_at_time_f(real_cam_t, fi_obs_mx, fi_obs_my);
            }
            Axes cur_axes = axes_from_w2v_lh(w2v);
            Axes prev_ax  = s->drawn_track_valid ? s->prev_drawn_axes : cur_axes;
            if (track_drawn_camera(s, cur_axes, cur_lead_yaw, cur_lead_pitch, fi_obs_mx, fi_obs_my, now)) {
                q_real.has_drawn_angles   = true;
                q_real.drawn_epoch        = s->drawn_epoch;
                q_real.drawn_yaw          = s->cum_drawn_yaw;
                q_real.drawn_pitch        = s->cum_drawn_pitch;
                q_real.has_drawn_axes     = true;
                q_real.drawn_axes         = cur_axes;
                q_interp.has_drawn_angles = true;
                q_interp.drawn_epoch      = s->drawn_epoch;
                q_interp.drawn_yaw        = 0.5 * (s->prev_drawn_yaw + s->cum_drawn_yaw);
                q_interp.drawn_pitch      = 0.5 * (s->prev_drawn_pitch + s->cum_drawn_pitch);
                q_interp.real_drawn_yaw   = s->cum_drawn_yaw;
                q_interp.real_drawn_pitch = s->cum_drawn_pitch;
                q_interp.has_drawn_axes   = true;
                q_interp.drawn_axes       = partway(prev_ax, cur_axes, 0.5);
                q_interp.real_drawn_axes  = cur_axes;
                s->prev_drawn_axes        = cur_axes;
            }

            // Keep FIFO tightly synchronized with Cyberpunk's verified 1-base-frame (2-present) FG pacing delay:
            // When FI_ENC(N) runs, Cyberpunk is presenting FI_ENC(N-1)'s [interp, real] pair!
            // (Verified to R^2=0.9938 on 90 FPS burst capture — eliminates frame-ahead drag & Draw Ahead bounce!)
            while (s->present_fifo.size() > 1) {
                s->present_fifo.pop_front();
            }
            if (s->has_pending_fi) {
                s->present_fifo.push_back(s->pending_fi_interp);
                s->present_fifo.push_back(s->pending_fi_real);
            } else {
                // Startup frame 0 seed until the 1-base-frame pipeline fills on the very next FI_ENC
                s->present_fifo.push_back(q_interp);
                s->present_fifo.push_back(q_real);
            }
            s->pending_fi_interp = q_interp;
            s->pending_fi_real   = q_real;
            s->has_pending_fi    = true;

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

    // Snapshot the finished HUDless interpolated outputTexture right before Cyberpunk draws the HUD onto it,
    // and run our 3-us GPU duplicate-frame detector against ownedColor (real(N))!
    if (post_interp_src && post_interp_dst && cmdBufObj && [cmdBufObj conformsToProtocol:@protocol(MTLCommandBuffer)]) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)cmdBufObj;
        blit_copy(cb, post_interp_src, post_interp_dst);
        if (s && s->warp_engine.ready() && post_real_dst && post_dup_buf) {
            s->warp_engine.encode_detect_fi_dup(cb, post_interp_dst, post_real_dst, post_dup_buf);
        }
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
            // On transition from MetalFX FI ON -> OFF, flush stale FG FIFO & reset auto-burst!
            if (s->status.metalfx_interpolator_seen) {
                s->present_fifo.clear();
                s->has_pending_fi    = false;
                s->has_last_popped   = false;
                s->drawn_track_valid = false;
                s->last_ts_da_seq    = 0;
                s->fg_real_spacing_us.store(0, std::memory_order_relaxed);
                s->burst_auto_count.store(0, std::memory_order_relaxed);
                s->burst_last_auto_us.store(0, std::memory_order_relaxed);
            }

            // Keep mouse_is_turning active in 1:1 mode whenever gameplay cursor is locked (otherwise returning
            // from the pause menu after toggling FI OFF would leave mouse_is_turning == false forever!)
            bool cursor_locked = (!g_cursor_hook_seen.load(std::memory_order_relaxed) ||
                                  g_cursor_hidden.load(std::memory_order_relaxed));
            if (cursor_locked) {
                s->mouse_is_turning        = true;
                s->status.mouse_is_turning = true;
            }

            // Seed exact sensitivity from Cyberpunk's look_turn hook when booting directly with FI OFF!
            if (s->calib_samples_x == 0 && s->cp_hooks && s->cp_hooks->look_hooked()) {
                LookTelemetry lt = s->cp_hooks->latest_look();
                if (lt.mouse_turns_view && std::fabs(lt.rad_per_count_x) > 1e-5) {
                    s->status.calib_rad_per_count_x = lt.rad_per_count_x;
                    s->status.calib_rad_per_count_y = (std::fabs(lt.rad_per_count_y) > 1e-5)
                                                          ? lt.rad_per_count_y
                                                          : lt.rad_per_count_x;
                    s->cp_hooks->set_fallback_calibration(s->status.calib_rad_per_count_x,
                                                          s->status.calib_rad_per_count_y);
                    s->mouse_is_turning = true;
                }
            }

            int64_t mx = 0, my = 0;
            uint64_t seq = s->input->latest_mouse(mx, my);
            id<MTLTexture> outTex   = safe_tex(self, @selector(outputTexture));
            id<MTLTexture> depthTex = safe_tex(self, @selector(depthTexture));
            BOOL depthRev = safe_bool(self, @selector(isDepthReversed), @selector(depthReversed), YES);
            s->latest.depth          = depthTex;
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
                // Verified 67.0 deg VFOV matches Cyberpunk's native 16:10 projection to <1%!
                s->latest.v2c = make_perspective_lh_revz(67.0f * 3.14159265f / 180.0f, asp, 0.02f);
                s->latest.has_matrices = true;
            }

            // CRITICAL: Attach exact Phase 4 DrawAheadState (read_mx, lead_yaw/pitch) in 1:1 mode!
            // Previously hook_ts_encode never passed DrawAheadState -> Frame Warp didn't subtract
            // Draw Ahead when Frame Interpolation was OFF, causing violent double-warp jitter!
            QueuedPresent q_ts{};
            q_ts.depth          = depthTex;
            q_ts.depth_reversed = depthRev;
            q_ts.near_plane     = 0.02f;
            q_ts.v2c            = s->latest.v2c;
            q_ts.is_interp      = false;
            q_ts.encoded_us     = now;
            q_ts.frame_index    = s->latest.frame_index;
            q_ts.cam_time_us    = (now > s->measured_lag_us) ? (now - s->measured_lag_us) : 0ULL;
            if (s->cp_hooks && s->cp_hooks->camera_hooked()) {
                DrawAheadState da = s->cp_hooks->latest_draw_ahead();
                if (da.valid && now >= da.handed_us && (now - da.handed_us) < 200000ULL) {
                    q_ts.has_handed  = true;
                    q_ts.handed_mx   = da.read_mx;
                    q_ts.handed_my   = da.read_my;
                    q_ts.handed_us   = da.handed_us;
                    q_ts.lead_yaw    = da.lead_yaw;
                    q_ts.lead_pitch  = da.lead_pitch;
                    q_ts.cam_time_us = da.handed_us;
                    // Integrate exact world-Z-up quaternion orientation from frame+0x340 (eliminates multi-thread read_mx jitter!)
                    if (da.seq != s->last_ts_da_seq) {
                        s->last_ts_da_seq = da.seq;
                        track_drawn_camera(s, da.drawn_axes, da.lead_yaw, da.lead_pitch, da.read_mx, da.read_my, now);
                        s->prev_drawn_axes = da.drawn_axes;
                    }
                    if (s->drawn_track_valid) {
                        q_ts.has_drawn_angles = true;
                        q_ts.drawn_epoch      = s->drawn_epoch;
                        q_ts.drawn_yaw        = s->cum_drawn_yaw;
                        q_ts.drawn_pitch      = s->cum_drawn_pitch;
                        q_ts.has_drawn_axes   = true;
                        q_ts.drawn_axes       = da.drawn_axes;
                    }
                }
            }
            while (s->present_fifo.size() > 1) {
                s->present_fifo.pop_front();
            }
            s->present_fifo.push_back(q_ts);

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

    id<MTLTexture> cap_ui = nil;
    {
        std::lock_guard<std::mutex> plk(s->pre_hud_mtx);
        s->backbuf_w   = uint32_t(backbuf.width);
        s->backbuf_h   = uint32_t(backbuf.height);
        s->backbuf_fmt = backbuf.pixelFormat;
        cap_ui         = s->captured_ui_tex;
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
            s->last_popped_qframe = qframe;
            s->has_last_popped    = true;
            has_qframe = true;
        } else if (s->status.metalfx_interpolator_seen && s->has_last_popped &&
                   s->last_popped_qframe.depth && s->last_popped_qframe.encoded_us > 0 &&
                   now > s->last_popped_qframe.encoded_us &&
                   (now - s->last_popped_qframe.encoded_us) < 120000ULL) {
            // Never drop lead_yaw to 0.00 if present_fifo momentarily runs dry between FI_ENC calls!
            qframe = s->last_popped_qframe;
            qframe.is_interp    = false;
            qframe.dup_diff_buf = nil;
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
        // Abort any half-finished burst so a pause/alt-tab never spans 40s or blocks autotest!
        int exp_b = 1;
        s->burst_state.compare_exchange_strong(exp_b, 0, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lk(s->mtx);
        s->mouse_is_turning = false;
        s->status.mouse_is_turning = false;
        if (s->drawn_track_valid) {
            s->drawn_track_valid = false;
            s->drawn_epoch++;
            std::lock_guard<std::mutex> tlk(s->live_track_mtx);
            s->live_drawn_epoch = s->drawn_epoch;
        }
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
        s->has_pending_fi    = false;
        s->has_last_popped   = false;
        s->drawn_track_valid = false;
        s->last_ts_da_seq    = 0;
        return;
    }

    bool is_fg_interp = qframe.is_interp;

    uint32_t w = uint32_t(backbuf.width);
    uint32_t h = uint32_t(backbuf.height);
    id<MTLTexture> ui_src = (cap_ui && cap_ui.width == w && cap_ui.height == h) ? cap_ui : qframe.ui_tex;
    ensure_staging(s, s->device, w, h, backbuf.pixelFormat, qframe.depth, ui_src);
    uint32_t stg_slot = (s->stg_idx++) % HookState::kStagingSlots;
    id<MTLTexture> stg_color = s->staging_color[stg_slot];
    id<MTLTexture> stg_depth = s->staging_depth[stg_slot];
    id<MTLTexture> stg_ui    = s->staging_ui[stg_slot];

    // Copy current backbuffer (and captured transparent UI target if present) into staging slots!
    blit_copy(cmdBuf, backbuf, stg_color);
    bool has_cap_ui = (cap_ui && stg_ui && cap_ui.width == w && cap_ui.height == h &&
                       cap_ui.pixelFormat == stg_ui.pixelFormat);
    if (has_cap_ui) {
        blit_copy(cmdBuf, cap_ui, stg_ui);
    }

    // Determine colour input & HUD mode:
    // Whenever Cyberpunk's separate full-res transparent UI render target (fmt=71 RGBA8Unorm_sRGB,
    // verified 141/144 world-zero + 3/144 HUD in baseline probe!) is captured, activate SeparateUiMask
    // immediately (no fragile one-shot loading-screen probe that can lock out HUD:UI!).
    id<MTLTexture> colour_in = stg_color;
    id<MTLTexture> ui_in     = nil;
    HudMode        hud_mode  = HudMode::None;
    float          pq_scale  = 0.0f;

    bool want_hud = s->cfg->hud_preserve.load(std::memory_order_relaxed);
    if (want_hud && has_cap_ui) {
        // colour_in = UI mask texture (scene_tex), ui_in = HDR10 backbuf (shown_tex / ui_or_backbuf)!
        colour_in = stg_ui;
        ui_in     = stg_color;
        hud_mode  = HudMode::SeparateUiMask;
    } else if (want_hud && qframe.ui_tex && !qframe.ui_composited && qframe.ui_tex.width == w && qframe.ui_tex.height == h) {
        ui_in    = qframe.ui_tex;
        hud_mode = HudMode::SeparateStraight;
    }

    // Look up the EXACT lag-aligned mouse counts Cyberpunk used to render THIS queued frame (full sub-pixel double)!
    // NOTE: dup_diff_buf (for Apple MetalFX fast-pan duplicate detection) is read INSIDE make_mats()
    // at LateLatchGate GPU wakeup time — AFTER cmdBuf_FI has 100% finished writing it on the GPU!
    double q_mx = 0.0, q_my = 0.0;
    double baked_lead_yaw = 0.0, baked_lead_pitch = 0.0;
    if (qframe.has_handed) {
        q_mx = qframe.handed_mx;
        q_my = qframe.handed_my;
        baked_lead_yaw   = qframe.lead_yaw;
        baked_lead_pitch = qframe.lead_pitch;
    } else if (qframe.cam_time_us > 0) {
        s->input->mouse_at_time_f(qframe.cam_time_us, q_mx, q_my);
    } else {
        s->input->latest_mouse_f(q_mx, q_my);
    }

    // Prepare paired real(N) fallback reference in case GPU dup_diff_buf detects a MetalFX duplicate frame!
    double alt_mx = q_mx, alt_my = q_my;
    double alt_lead_yaw = baked_lead_yaw, alt_lead_pitch = baked_lead_pitch;
    bool   has_alt_real = false;
    if (qframe.is_interp && qframe.dup_diff_buf != nil) {
        if (qframe.has_real_handed) {
            alt_mx = qframe.real_handed_mx;
            alt_my = qframe.real_handed_my;
            alt_lead_yaw   = qframe.real_lead_yaw;
            alt_lead_pitch = qframe.real_lead_pitch;
            has_alt_real = true;
        } else if (qframe.real_cam_time_us > 0) {
            s->input->mouse_at_time_f(qframe.real_cam_time_us, alt_mx, alt_my);
            alt_lead_yaw = alt_lead_pitch = 0.0;
            has_alt_real = true;
        }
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
    double ref_mx = frozen ? s->frozen_mouse_x : q_mx;
    double ref_my = frozen ? s->frozen_mouse_y : q_my;

    uint64_t spacing_us = 0ULL;
    float zoom_deg      = s->cfg->zoom_out_deg.load(std::memory_order_relaxed);
    bool  has_prev      = false;
    CapturedFrame snap{};
    snap.depth          = qframe.depth;
    snap.hudless_color  = qframe.hudless_color;
    snap.prev_color     = nil;
    snap.depth_reversed = qframe.depth_reversed;
    snap.near_plane     = qframe.near_plane;
    snap.captured_us    = qframe.cam_time_us ? qframe.cam_time_us : qframe.encoded_us;
    snap.frame_index    = qframe.frame_index;

    // Optional per-frame burst metadata shared with LateLatchGate so burst_metrics.csv records exact GPU angles!
    std::shared_ptr<BurstFrameMeta> bmeta;
    int burst_slot = -1;
    if (s->burst_state.load(std::memory_order_acquire) == 1) {
        uint32_t idx = s->burst_captured.load(std::memory_order_relaxed);
        if (idx < HookState::kBurstCount) {
            burst_slot = int(idx);
            bmeta = std::make_shared<BurstFrameMeta>();
            bmeta->idx            = idx;
            bmeta->present_us     = now;
            bmeta->fi_num         = snap.frame_index;
            bmeta->is_interp      = is_fg_interp;
            bmeta->has_da         = qframe.has_handed;
            bmeta->ref_mx         = ref_mx;
            bmeta->ref_my         = ref_my;
            bmeta->lead_yaw_deg   = baked_lead_yaw   * 57.29578;
            bmeta->lead_pitch_deg = baked_lead_pitch * 57.29578;
            bmeta->calib_x        = s->status.calib_rad_per_count_x;
            bmeta->calib_y        = s->status.calib_rad_per_count_y;
            bmeta->hud_mode       = static_cast<uint32_t>(hud_mode);
            bmeta->fi_dup         = 0;
            bmeta->fi_diff        = -1.0f;
        }
    }

    // Use clean camera-origin world-Z-up rotation math (ZERO Dutch-angle roll, ZERO vertical bow,
    // ZERO world-translation float32 precision loss, and epoch-safe across menus/cutscenes!).
    uint64_t enc_frame_idx     = snap.frame_index;
    bool     enc_is_interp     = is_fg_interp;
    uint64_t enc_cap_us        = snap.captured_us;
    bool     enc_fg_active     = s->status.metalfx_interpolator_seen && !frozen;
    bool     enc_has_drawn     = qframe.has_drawn_angles && !frozen;
    uint64_t enc_drawn_epoch   = qframe.drawn_epoch;
    double   enc_drawn_yaw     = qframe.drawn_yaw;
    double   enc_drawn_pitch   = qframe.drawn_pitch;
    double   enc_real_drawn_y  = qframe.real_drawn_yaw;
    double   enc_real_drawn_p  = qframe.real_drawn_pitch;
    bool     enc_has_axes      = qframe.has_drawn_axes && !frozen;
    Axes     enc_drawn_axes    = qframe.drawn_axes;
    Axes     enc_real_axes     = qframe.real_drawn_axes;
    id<MTLBuffer> enc_dup_buf  = (!frozen && is_fg_interp) ? qframe.dup_diff_buf : nil;
    auto make_mats = [s, rendered_w2v, rendered_v2c, ref_mx, ref_my, alt_mx, alt_my,
                      alt_lead_yaw, alt_lead_pitch, has_alt_real, enc_dup_buf, enc_fg_active,
                      enc_has_drawn, enc_drawn_epoch, enc_drawn_yaw, enc_drawn_pitch,
                      enc_real_drawn_y, enc_real_drawn_p, enc_has_axes, enc_drawn_axes, enc_real_axes,
                      spacing_us, zoom_deg, baked_lead_yaw, baked_lead_pitch,
                      enc_frame_idx, enc_is_interp, enc_cap_us, now, bmeta]
                     (WarpMatricesGPU& out_m, uint64_t sample_us) -> bool {
        uint64_t t_eff = sample_us ? sample_us : now;

        // 1. Dynamic 1:1 Spaced FG Aims (chasmlol's FG pacing fix!):
        //    MetalFX GPU wakes unevenly (~7.5ms for interp, ~15ms for real) while display scanout is 1:1 (~11.25ms each).
        //    Pulling real=0's aim back by (real_gap - base_period/2) makes EVERY frame advance by an identical
        //    half-period (11.25ms / 11.25ms), eliminating the 2:1 (-15px/-29px) micro-stutter completely!
        uint64_t fg_back_us = 0ULL;
        if (enc_fg_active && sample_us > 0) {
            if (enc_is_interp) {
                s->fg_last_interp_wake_us.store(t_eff, std::memory_order_relaxed);
            } else {
                uint64_t prev_r = s->fg_last_real_wake_us.exchange(t_eff, std::memory_order_relaxed);
                uint64_t prev_i = s->fg_last_interp_wake_us.load(std::memory_order_relaxed);
                if (prev_r > 0 && t_eff > prev_r) {
                    uint64_t dt_r = t_eff - prev_r;
                    if (dt_r >= 8000ULL && dt_r <= 80000ULL) {
                        uint64_t cur_p = s->fg_base_period_us.load(std::memory_order_relaxed);
                        uint64_t new_p = (cur_p * 7 + dt_r) / 8;
                        s->fg_base_period_us.store(new_p, std::memory_order_relaxed);
                        if (prev_i > prev_r && t_eff > prev_i) {
                            uint64_t gap_ir = t_eff - prev_i;
                            uint64_t half_p = new_p / 2;
                            uint64_t want = (gap_ir > half_p) ? std::min<uint64_t>(gap_ir - half_p, new_p / 2) : 0ULL;
                            uint64_t cur_sp = s->fg_real_spacing_us.load(std::memory_order_relaxed);
                            s->fg_real_spacing_us.store(cur_sp == 0 ? want : ((cur_sp * 3 + want) / 4), std::memory_order_relaxed);
                        }
                    }
                }
                fg_back_us = s->fg_real_spacing_us.load(std::memory_order_relaxed);
            }
        } else if (enc_fg_active && !enc_is_interp) {
            fg_back_us = s->fg_real_spacing_us.load(std::memory_order_relaxed);
        }

        // 2. Late-Latched GPU Duplicate-Frame Check (now guaranteed AFTER cmdBuf_FI finished on GPU!):
        //    If Apple MetalFX optical flow aborted and duplicated real(N) into outputTexture (diff < 0.008),
        //    use real(N)'s exact camera instead of the 50% midpoint -> ZERO -50px backward teleports!
        double eff_ref_mx = ref_mx, eff_ref_my = ref_my;
        double eff_lead_y = baked_lead_yaw, eff_lead_p = baked_lead_pitch;
        double eff_drawn_y = enc_drawn_yaw, eff_drawn_p = enc_drawn_pitch;
        Axes   eff_axes    = enc_drawn_axes;
        int    dup_det    = 0;
        float  dup_diff   = -1.0f;
        if (enc_dup_buf != nil && has_alt_real) {
            dup_diff = *(const float*)enc_dup_buf.contents;
            if (dup_diff >= 0.0f && dup_diff < 0.008f) {
                dup_det     = 1;
                eff_ref_mx  = alt_mx;
                eff_ref_my  = alt_my;
                eff_lead_y  = alt_lead_yaw;
                eff_lead_p  = alt_lead_pitch;
                eff_drawn_y = enc_real_drawn_y;
                eff_drawn_p = enc_real_drawn_p;
                eff_axes    = enc_real_axes;
            }
        }

        int delay_ms = s->cfg->input_delay_ms.load(std::memory_order_relaxed);
        uint64_t back_us = uint64_t(delay_ms) * 1000ULL + spacing_us + fg_back_us;
        uint64_t aim_us  = (back_us > 0 && t_eff > back_us) ? (t_eff - back_us) : 0ULL;

        float dyaw = 0.0f, dpitch = 0.0f;
        double cur_mx = 0.0, cur_my = 0.0;
        double live_off_y = 0.0, live_off_p = 0.0, live_rx = 0.0, live_ry = 0.0;
        uint64_t live_ep = 0;
        {
            std::lock_guard<std::mutex> tlk(s->live_track_mtx);
            live_off_y = s->live_off_yaw;
            live_off_p = s->live_off_pitch;
            live_rx    = s->live_rpc_x;
            live_ry    = s->live_rpc_y;
            live_ep    = s->live_drawn_epoch;
        }
        if (enc_has_drawn && enc_drawn_epoch == live_ep && std::fabs(live_rx) > 1e-6) {
            if (aim_us > 0) {
                s->input->mouse_at_time_f(aim_us, cur_mx, cur_my);
            } else {
                s->input->latest_mouse_f(cur_mx, cur_my);
            }
            double scale = s->sens_scale.load(std::memory_order_relaxed);
            double target_y = live_off_y + cur_mx * live_rx * scale;
            double target_p = live_off_p + cur_my * live_ry * scale;
            dyaw   = float(std::clamp(target_y - eff_drawn_y, -0.96, 0.96));
            dpitch = float(std::clamp(target_p - eff_drawn_p, -0.61, 0.61));
        } else {
            compute_delta_angles(s, eff_ref_mx, eff_ref_my, aim_us, eff_lead_y, eff_lead_p,
                                 dyaw, dpitch, &cur_mx, &cur_my);
        }

        simd::float4x4 target_v2c = zoom_out_projection(rendered_v2c, zoom_deg);
        if (enc_has_axes) {
            build_world_zup_rotation_warp_matrices(out_m, eff_axes, dyaw, dpitch, target_v2c, rendered_v2c);
        } else {
            build_pure_rotation_warp_matrices(out_m, dyaw, dpitch, target_v2c, rendered_v2c);
        }
        (void)rendered_w2v;

        float deg = std::sqrt(dyaw * dyaw + dpitch * dpitch) * 57.29578f;
        if (s->telemetry) {
            s->telemetry->last_warp_deg.store(deg, std::memory_order_relaxed);
        }
        if (bmeta) {
            bmeta->late_us        = t_eff;
            bmeta->gpu_age_us     = int64_t(t_eff - enc_cap_us);
            bmeta->warp_deg       = deg;
            bmeta->dyaw_deg       = dyaw * 57.29578f;
            bmeta->dpitch_deg     = dpitch * 57.29578f;
            bmeta->ref_mx         = eff_ref_mx;
            bmeta->ref_my         = eff_ref_my;
            bmeta->lead_yaw_deg   = eff_lead_y * 57.29578;
            bmeta->lead_pitch_deg = eff_lead_p * 57.29578;
            bmeta->cur_mx         = cur_mx;
            bmeta->cur_my         = cur_my;
            bmeta->fi_dup         = dup_det;
            bmeta->fi_diff        = dup_diff;
            bmeta->pitch_deg      = enc_has_axes
                                        ? (std::asin(std::clamp(eff_axes.fwd.z, -1.0, 1.0)) * 57.29578)
                                        : 0.0;
            int64_t rmx = 0, rmy = 0;
            s->input->latest_raw_mouse(rmx, rmy);
            bmeta->raw_mx = rmx;
            bmeta->raw_my = rmy;
            if (s->cp_hooks) {
                LookTelemetry lt = s->cp_hooks->latest_look();
                bmeta->cum_said_x  = lt.cum_said_x;
                bmeta->cum_yaw_deg = lt.cum_yaw_deg;
            }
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

    // Auto-arm up to 3 fast-swipe bursts (works in BOTH MetalFX FI ON and 1:1 FI OFF modes!)
    bool calib_ready = (s->calib_samples_x >= 3) ||
                       (std::fabs(s->status.calib_rad_per_count_x) > 1e-5);
    if (s->burst_auto_arm.load(std::memory_order_relaxed) &&
        calib_ready &&
        s->burst_state.load(std::memory_order_relaxed) == 0) {
        uint32_t cnt  = s->burst_auto_count.load(std::memory_order_relaxed);
        uint64_t last = s->burst_last_auto_us.load(std::memory_order_relaxed);
        float    wdeg = s->telemetry ? s->telemetry->last_warp_deg.load(std::memory_order_relaxed) : 0.0f;
        float    trig = s->status.metalfx_interpolator_seen ? 3.0f : 1.5f;
        if (cnt < 3 && wdeg >= trig && (last == 0 || (now > last && (now - last) >= 3000000ULL))) {
            s->burst_auto_count.store(cnt + 1, std::memory_order_relaxed);
            s->burst_last_auto_us.store(now, std::memory_order_relaxed);
            trigger_frame_burst();
        }
    }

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
                                : ((hud_mode == HudMode::SeparateUiMask) ? "UI" : "EXACT");
            const char* rec_tag = "";
            if (burst_slot >= 0) {
                rec_tag = " | REC";
            } else {
                uint64_t su = s->burst_saved_us.load(std::memory_order_relaxed);
                if (su > 0 && now > su && (now - su) < 2500000ULL) rec_tag = " | SNAP:OK";
            }
            snprintf(osd_buf, sizeof(osd_buf),
                     "WARP:ON | BASE:%.0f SHOWN:%.0f FPS | GPU:%.1fMS LAT:%.0f->%.1fMS | DA:%s HUD:%s%s",
                     s->telemetry->base_fps.load(std::memory_order_relaxed),
                     s->telemetry->shown_fps.load(std::memory_order_relaxed),
                     s->telemetry->gpu_warp_ms.load(std::memory_order_relaxed),
                     s->telemetry->game_latency_ms.load(std::memory_order_relaxed),
                     s->telemetry->warp_latency_ms.load(std::memory_order_relaxed),
                     (s->cp_hooks && s->cp_hooks->camera_hooked()) ? "ON" : "OFF",
                     hud_tag, rec_tag);
            s->warp_engine.encode_osd(cmdBuf, backbuf, osd_buf);
        }

        // Zero-stutter 90 FPS GPU Side-by-Side (PRE-WARP | POST-WARP) burst capture!
        if (burst_slot >= 0 && (backbuf.usage & MTLTextureUsageShaderRead) != 0) {
            if (!s->burst_tex[0]) {
                MTLTextureDescriptor* sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                              width:HookState::kBurstW
                                                                                             height:HookState::kBurstH
                                                                                          mipmapped:NO];
                sd.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
                sd.storageMode = MTLStorageModeShared;
                for (uint32_t bi = 0; bi < HookState::kBurstCount; ++bi) {
                    s->burst_tex[bi] = [s->device newTextureWithDescriptor:sd];
                    s->burst_tex[bi].label = [NSString stringWithFormat:@"FrameWarp.Burst.%u", bi];
                }
            }
            bool is_hdr = (backbuf.pixelFormat == MTLPixelFormatRGBA16Float ||
                           backbuf.pixelFormat == MTLPixelFormatRGB10A2Unorm ||
                           backbuf.pixelFormat == MTLPixelFormatBGR10A2Unorm);
            s->burst_meta[burst_slot] = bmeta;
            s->warp_engine.encode_snap_sidebyside(cmdBuf, stg_color, backbuf, s->burst_tex[burst_slot], is_hdr);
            uint32_t next_idx = uint32_t(burst_slot) + 1;
            s->burst_captured.store(next_idx, std::memory_order_release);
            if (next_idx >= HookState::kBurstCount) {
                s->burst_state.store(2, std::memory_order_release);
                [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> /*cb*/) {
                    save_burst_async(s);
                }];
            }
        }
        if (s->diag_lines < 60) {
            diag_log(s, "PRESENT(%s arg=%.4f) t=%llu us | fi#=%llu p_since_fi=%u fg_interp=%d | "
                        "backbuf=%p hudless=%p hud_mode=%u vm=%.2f | warp_deg=%.3f | ref_mx=%.2f cur_age=%lldus",
                     present_sel, present_arg, (unsigned long long)now,
                     (unsigned long long)snap.frame_index, s->presents_since_fi, is_fg_interp ? 1 : 0,
                     (__bridge void*)backbuf, (__bridge void*)snap.hudless_color,
                     (unsigned)hud_mode, req.viewmodel_metres,
                     s->telemetry->last_warp_deg.load(std::memory_order_relaxed),
                     ref_mx, (long long)(now - snap.captured_us));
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
                        calib_ready &&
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
                if (ui_in && hud_mode != HudMode::SeparateUiMask) blit_copy(cmdBuf, ui_in, stg_ui);

                ExtraFrameSnapshot esnap{};
                esnap.colour         = colour_in;
                esnap.depth          = stg_depth ? stg_depth : snap.depth;
                esnap.ui_or_backbuf  = (hud_mode == HudMode::SeparateUiMask) ? stg_color : (stg_ui ? stg_ui : ui_in);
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
                if (s->backbuf_w > 0 && c0.width == s->backbuf_w && c0.height == s->backbuf_h) {
                    MTLLoadAction la = rpd.colorAttachments[0].loadAction;
                    // Capture Cyberpunk's dedicated full-res transparent UI render target (RGBA8Unorm_sRGB, load=Clear, depth=nil)!
                    if ((c0.pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB || c0.pixelFormat == MTLPixelFormatRGBA8Unorm) &&
                        la == MTLLoadActionClear) {
                        s->captured_ui_tex = c0;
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
    // Reflex-1 style low-latency swapchain: cap drawable queue from 3 -> 2 (~18ms lower queue lag at 4K
    // and halves uncovered warp border width!).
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
    if (const char* sb = getenv("FRAMEWARP_SNAP_BURST"); sb && atoi(sb) != 0) {
        g_state->burst_auto_arm.store(true, std::memory_order_relaxed);
    }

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

void trigger_frame_burst(const char* label) {
    if (!g_state) return;
    int expected = 0;
    bool armed = g_state->burst_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel);
    // Allow explicit named autotest triggers to preempt a stale/half-finished recording burst (state==1)
    if (!armed && label && *label && expected == 1) {
        armed = true;
    }
    if (armed) {
        {
            std::lock_guard<std::mutex> lk(g_state->mtx);
            g_state->burst_label = (label && *label) ? std::string(label) : std::string();
        }
        g_state->burst_captured.store(0, std::memory_order_release);
        fprintf(stderr, "[FrameWarp] Armed 16-frame 90 FPS GPU burst capture%s%s...\n",
                (label && *label) ? " [" : "", (label && *label) ? label : "");
    }
}

void set_auto_burst_enabled(bool enabled) {
    if (!g_state) return;
    g_state->burst_auto_arm.store(enabled, std::memory_order_relaxed);
    if (enabled) {
        g_state->burst_auto_count.store(0, std::memory_order_relaxed);
    }
}

} // namespace fw
