// Phase 1: MetalWarpLab — Standalone macOS Reflex 2 Frame Warp Interactive Testbed.
// Lets you visually experience and benchmark every feature of chasmlol/reflex2-framewarp-reshade
// natively on Apple Silicon / Metal:
//   - Artificial low base FPS cap (30 / 45 / 60 / 120 FPS) so latency drops are dramatic & unmistakable
//   - Late-latched Metal Frame Warp (MTLSharedEvent + UMA MatrixBuffer)
//   - Extra Frames overlay (borderless click-through NSWindow + CAMetalLayer up to 120Hz/240Hz+)
//   - Reversed-Z depth buffer, near-depth viewmodel exclusion, crisp unwarped HUD
//   - Draw Ahead prediction, Input Delay slider, Edge Blur, Freeze Frame, Zoom Out, Black Disocclusions

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/CAMetalLayer.h>

#include "core/camera_math.h"
#include "core/config.h"
#include "core/extra_frames.h"
#include "core/input_hid.h"
#include "core/late_latch.h"
#include "core/warp_engine.h"
#include "embedded_shaders.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

using namespace fw;

struct alignas(16) LabSceneUniforms {
    simd::float4x4 view_proj;
    simd::float4x4 model;
    simd::float4   color_tint;
    float          time_sec;
    float          is_viewmodel;
    float          _pad0;
    float          _pad1;
};

struct alignas(16) LabHudUniforms {
    uint32_t size[2];
    float    warp_enabled;
    float    time_sec;
    float    base_fps;
    float    shown_fps;
    float    game_lat_ms;
    float    warp_lat_ms;
};

static std::vector<float> make_unit_cube_verts() {
    // 36 vertices, 8 floats each: pos(3), normal(3), uv(2)
    struct Face { float n[3]; float p[4][3]; };
    static const Face faces[6] = {
        {{ 0, 0, 1}, {{-0.5f,-0.5f, 0.5f}, { 0.5f,-0.5f, 0.5f}, { 0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f}}},
        {{ 0, 0,-1}, {{ 0.5f,-0.5f,-0.5f}, {-0.5f,-0.5f,-0.5f}, {-0.5f, 0.5f,-0.5f}, { 0.5f, 0.5f,-0.5f}}},
        {{ 1, 0, 0}, {{ 0.5f,-0.5f, 0.5f}, { 0.5f,-0.5f,-0.5f}, { 0.5f, 0.5f,-0.5f}, { 0.5f, 0.5f, 0.5f}}},
        {{-1, 0, 0}, {{-0.5f,-0.5f,-0.5f}, {-0.5f,-0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f,-0.5f}}},
        {{ 0, 1, 0}, {{-0.5f, 0.5f, 0.5f}, { 0.5f, 0.5f, 0.5f}, { 0.5f, 0.5f,-0.5f}, {-0.5f, 0.5f,-0.5f}}},
        {{ 0,-1, 0}, {{-0.5f,-0.5f,-0.5f}, { 0.5f,-0.5f,-0.5f}, { 0.5f,-0.5f, 0.5f}, {-0.5f,-0.5f, 0.5f}}},
    };
    static const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    static const int idx[6] = {0,1,2, 0,2,3};
    std::vector<float> out;
    out.reserve(6 * 6 * 8);
    for (const auto& f : faces) {
        for (int k : idx) {
            out.push_back(f.p[k][0]); out.push_back(f.p[k][1]); out.push_back(f.p[k][2]);
            out.push_back(f.n[0]);    out.push_back(f.n[1]);    out.push_back(f.n[2]);
            out.push_back(uvs[k][0]); out.push_back(uvs[k][1]);
        }
    }
    return out;
}

static simd::float4x4 make_trs(float tx, float ty, float tz, float sx, float sy, float sz) {
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0][0] = sx;
    m.columns[1][1] = sy;
    m.columns[2][2] = sz;
    m.columns[3]    = {tx, ty, tz, 1.0f};
    return m;
}

@interface LabView : MTKView
@property (nonatomic, assign) BOOL cursorCaptured;
@property (nonatomic, copy) void (^onKeyDown)(unsigned short keyCode, NSString* chars);
@property (nonatomic, copy) void (^onMouseDelta)(float dx, float dy);
@end

@implementation LabView
- (BOOL)acceptsFirstResponder { return YES; }

- (void)mouseDown:(NSEvent*)event {
    if (!self.cursorCaptured) {
        self.cursorCaptured = YES;
        CGAssociateMouseAndMouseCursorPosition(false);
        [NSCursor hide];
    }
}

- (void)mouseMoved:(NSEvent*)event {
    if (self.cursorCaptured && self.onMouseDelta) {
        self.onMouseDelta(float(event.deltaX), float(event.deltaY));
    }
}

- (void)mouseDragged:(NSEvent*)event {
    [self mouseMoved:event];
}

- (void)keyDown:(NSEvent*)event {
    if (event.keyCode == 53 && self.cursorCaptured) { // ESC releases cursor
        self.cursorCaptured = NO;
        CGAssociateMouseAndMouseCursorPosition(true);
        [NSCursor unhide];
        return;
    }
    if (self.onKeyDown) {
        self.onKeyDown(event.keyCode, [event charactersIgnoringModifiers]);
    }
}
@end

@interface LabAppDelegate : NSObject <NSApplicationDelegate, MTKViewDelegate>
@property (nonatomic, strong) NSWindow* window;
@property (nonatomic, strong) LabView*  mtkView;
@end

@implementation LabAppDelegate {
    id<MTLDevice>              _device;
    id<MTLCommandQueue>        _queue;
    id<MTLRenderPipelineState> _scenePSO;
    id<MTLRenderPipelineState> _blitPSO;
    id<MTLComputePipelineState> _hudPSO;
    id<MTLDepthStencilState>   _depthState;
    id<MTLBuffer>              _cubeVB;

    // Scene offscreen textures (2-ring for prev_colour history)
    id<MTLTexture> _sceneColour[2];
    id<MTLTexture> _sceneDepth;
    id<MTLTexture> _uiTex;
    id<MTLTexture> _warpedOut;
    uint32_t       _texW, _texH;
    int            _ringIdx;

    Config             _cfg;
    Telemetry          _telemetry;
    RawInputCapture    _input;
    MetalWarpEngine    _warpEngine;
    LateLatchGate      _lateLatch;
    ExtraFramesOverlay _extraOverlay;

    // Simulated game state (intentionally throttled to _baseFpsCap to simulate heavy Path Tracing!)
    std::atomic<int>    _baseFpsCap;
    double              _sensRadPerCount;
    double              _gameYaw, _gamePitch;
    int64_t             _gameMouseX, _gameMouseY;
    Vec3                _eyePos;
    bool                _hasPrev;
    simd::float4x4      _prevW2V, _prevV2C;

    // Freeze frame state
    bool                _frozenValid;
    simd::float4x4      _frozenW2V, _frozenV2C;
    int64_t             _frozenMouseX, _frozenMouseY;

    uint64_t            _startUs;
    uint64_t            _lastBaseFrameUs;
    uint64_t            _fpsWindowUs;
    uint64_t            _baseFrameCount;
}

- (void)ensureTextures:(uint32_t)w height:(uint32_t)h {
    if (_texW == w && _texH == h && _sceneColour[0] && _sceneDepth && _uiTex && _warpedOut) return;
    _texW = w; _texH = h;
    _hasPrev = false;
    _frozenValid = false;

    auto mkColor = ^(NSString* label) {
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:w height:h mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> t = [_device newTextureWithDescriptor:d];
        t.label = label;
        return t;
    };

    _sceneColour[0] = mkColor(@"Lab.SceneColor0");
    _sceneColour[1] = mkColor(@"Lab.SceneColor1");
    _uiTex          = mkColor(@"Lab.UI");
    _warpedOut      = mkColor(@"Lab.WarpedOut");

    MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                  width:w height:h mipmapped:NO];
    dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    dd.storageMode = MTLStorageModePrivate;
    _sceneDepth = [_device newTextureWithDescriptor:dd];
    _sceneDepth.label = @"Lab.SceneDepth";
}

- (void)applicationDidFinishLaunching:(NSNotification*)note {
    _device = MTLCreateSystemDefaultDevice();
    _queue  = [_device newCommandQueue];
    _baseFpsCap.store(45); // Default 45 FPS base so Frame Warp & Extra Frames are immediately obvious!
    _sensRadPerCount = 0.0022;
    _eyePos = {0.0, 2.2, 12.0};
    _startUs = now_us();
    _fpsWindowUs = _startUs;

    NSRect frame = NSMakeRect(120, 120, 1280, 720);
    _window = [[NSWindow alloc] initWithContentRect:frame
                                          styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                     NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable)
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.title = @"MetalWarpLab — Click to capture mouse (ESC release, F10 Warp, E ExtraFPS, 1-4 BaseFPS)";
    _window.acceptsMouseMovedEvents = YES;

    _mtkView = [[LabView alloc] initWithFrame:frame device:_device];
    _mtkView.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    _mtkView.preferredFramesPerSecond = 120;
    _mtkView.delegate = self;
    _window.contentView = _mtkView;
    [_window makeKeyAndOrderFront:nil];
    [_window makeFirstResponder:_mtkView];
    [NSApp activateIgnoringOtherApps:YES];

    // Compile lab scene shaders
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:fw_shaders::k_lab_scene_metal];
    id<MTLLibrary> lib = [_device newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "Lab shader compile failed: %s\n", [[err localizedDescription] UTF8String]);
        [NSApp terminate:nil];
        return;
    }

    MTLRenderPipelineDescriptor* spd = [[MTLRenderPipelineDescriptor alloc] init];
    spd.vertexFunction   = [lib newFunctionWithName:@"lab_scene_vs"];
    spd.fragmentFunction = [lib newFunctionWithName:@"lab_scene_fs"];
    spd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    spd.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
    _scenePSO = [_device newRenderPipelineStateWithDescriptor:spd error:&err];

    MTLRenderPipelineDescriptor* bpd = [[MTLRenderPipelineDescriptor alloc] init];
    bpd.vertexFunction   = [lib newFunctionWithName:@"lab_blit_vs"];
    bpd.fragmentFunction = [lib newFunctionWithName:@"lab_blit_fs"];
    bpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    _blitPSO = [_device newRenderPipelineStateWithDescriptor:bpd error:&err];

    _hudPSO = [_device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lab_draw_hud"] error:&err];
    if (!_scenePSO || !_blitPSO || !_hudPSO) {
        fprintf(stderr, "[MetalWarpLab] Pipeline state creation failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        [NSApp terminate:nil];
        return;
    }

    // Reversed-Z depth state (Greater, clear to 0.0)
    MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionGreater;
    dsd.depthWriteEnabled    = YES;
    _depthState = [_device newDepthStencilStateWithDescriptor:dsd];

    auto verts = make_unit_cube_verts();
    _cubeVB = [_device newBufferWithBytes:verts.data() length:verts.size() * sizeof(float)
                                  options:MTLResourceStorageModeShared];

    // Init Frame Warp Engine, Late-Latch Gate, Raw HID Input, and Extra Frames Overlay
    if (!_warpEngine.init(_device)) {
        fprintf(stderr, "MetalWarpEngine init failed: %s\n", _warpEngine.status().c_str());
        [NSApp terminate:nil];
        return;
    }
    _lateLatch.init(_device);
    bool hid_ok = _input.start();
    printf("[MetalWarpLab] GPU: %s | IOHIDManager raw mouse: %s\n",
           [[_device name] UTF8String], hid_ok ? "ACTIVE" : "fallback (NSEvent delta)");
    printf("[MetalWarpLab] Controls:\n"
           "  Click window : Capture mouse (ESC to release)\n"
           "  1 / 2 / 3 / 4: Base FPS cap = 30 / 45 / 60 / 120 FPS\n"
           "  F10 or W     : Toggle Frame Warp ON/OFF\n"
           "  E            : Cycle Extra Frames (OFF / 120 / 240 / Uncapped)\n"
           "  F            : Freeze Frame (look around inside 1 frozen frame!)\n"
           "  B            : Toggle Black Disocclusion debug view\n"
           "  [ / ]        : Zoom Out FOV (0..70 deg)\n"
           "  G            : Cycle Edge Blur (0 / 0.5 / 1.0 / 1.5)\n"
           "  - / =        : Input Delay (-/+ 5 ms)\n"
           "  PgUp / PgDn  : Draw Ahead (+/- 0.10)\n"
           "  V            : Toggle Viewmodel Exclusion (0.75m / OFF)\n"
           "  L            : Toggle MTLSharedEvent Late-Latching\n");

    _extraOverlay.init(_device, _window, &_cfg, &_telemetry);

    __weak LabAppDelegate* weakSelf = self;
    _extraOverlay.set_aim_callback([weakSelf](const ExtraFrameSnapshot& snap,
                                              simd::float4x4& out_w2v,
                                              simd::float4x4& out_v2c,
                                              bool& out_pure_rot) {
        LabAppDelegate* s = weakSelf;
        if (!s) return;
        int64_t mx = 0, my = 0;
        int delay = s->_cfg.input_delay_ms.load(std::memory_order_relaxed);
        if (delay > 0) s->_input.mouse_at_time(now_us() - uint64_t(delay) * 1000ULL, mx, my);
        else           s->_input.latest_mouse(mx, my);

        // Compute delta relative to frozen or game base mouse counts
        int64_t bx = s->_cfg.freeze_frame.load() ? s->_frozenMouseX : s->_gameMouseX;
        int64_t by = s->_cfg.freeze_frame.load() ? s->_frozenMouseY : s->_gameMouseY;
        float dyaw   = float(double(mx - bx) * s->_sensRadPerCount);
        float dpitch = float(double(my - by) * s->_sensRadPerCount);
        out_w2v = rotate_view_matrix(snap.rendered_w2v, dyaw, dpitch, true);
        out_v2c = snap.rendered_v2c;
        out_pure_rot = true;
    });

    // NSEvent delta fallback (always works even without Input Monitoring permission!)
    _mtkView.onMouseDelta = ^(float dx, float dy) {
        LabAppDelegate* s = weakSelf;
        if (!s || s->_input.hid_active()) return;
        s->_input.inject_mouse_delta(int32_t(std::lround(dx)), int32_t(std::lround(dy)));
    };

    _mtkView.onKeyDown = ^(unsigned short keyCode, NSString* chars) {
        LabAppDelegate* s = weakSelf;
        if (!s) return;
        unichar ch = (chars.length > 0) ? [chars characterAtIndex:0] : 0;
        if (keyCode == 109 || ch == 'w' || ch == 'W') { // F10 or W
            bool v = !s->_cfg.enabled.load();
            s->_cfg.enabled.store(v);
            if (!v) s->_extraOverlay.sync_with_host_window(false);
        } else if (ch == '1') { s->_baseFpsCap.store(30);
        } else if (ch == '2') { s->_baseFpsCap.store(45);
        } else if (ch == '3') { s->_baseFpsCap.store(60);
        } else if (ch == '4') { s->_baseFpsCap.store(120);
        } else if (ch == 'e' || ch == 'E') {
            int cur = s->_cfg.extra_fps.load();
            int next = (cur == 0) ? 120 : (cur == 120) ? 240 : (cur == 240) ? 1000 : 0;
            s->_cfg.extra_fps.store(next);
            s->_extraOverlay.sync_with_host_window(next > 0 && s->_cfg.enabled.load());
        } else if (ch == 'f' || ch == 'F') {
            bool fr = !s->_cfg.freeze_frame.load();
            s->_cfg.freeze_frame.store(fr);
            if (!fr) s->_frozenValid = false;
        } else if (ch == 'b' || ch == 'B') {
            s->_cfg.debug_black_holes.store(!s->_cfg.debug_black_holes.load());
        } else if (ch == '[') {
            s->_cfg.zoom_out_deg.store(std::max(0.0f, s->_cfg.zoom_out_deg.load() - 10.0f));
        } else if (ch == ']') {
            s->_cfg.zoom_out_deg.store(std::min(70.0f, s->_cfg.zoom_out_deg.load() + 10.0f));
        } else if (ch == 'g' || ch == 'G') {
            float g = s->_cfg.edge_blur.load();
            s->_cfg.edge_blur.store(g < 0.1f ? 0.5f : g < 0.8f ? 1.0f : g < 1.3f ? 1.5f : 0.0f);
        } else if (ch == '-') {
            s->_cfg.input_delay_ms.store(std::max(0, s->_cfg.input_delay_ms.load() - 5));
        } else if (ch == '=' || ch == '+') {
            s->_cfg.input_delay_ms.store(std::min(50, s->_cfg.input_delay_ms.load() + 5));
        } else if (keyCode == 116) { // PageUp
            s->_cfg.draw_ahead.store(std::min(2.0f, s->_cfg.draw_ahead.load() + 0.10f));
        } else if (keyCode == 121) { // PageDown
            s->_cfg.draw_ahead.store(std::max(0.0f, s->_cfg.draw_ahead.load() - 0.10f));
        } else if (ch == 'v' || ch == 'V') {
            s->_cfg.viewmodel_metres.store(s->_cfg.viewmodel_metres.load() > 0.1f ? 0.0f : 0.75f);
        } else if (ch == 'l' || ch == 'L') {
            s->_cfg.late_latch_enabled.store(!s->_cfg.late_latch_enabled.load());
        }
    };
}

- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {
    (void)view; (void)size;
}

- (void)drawInMTKView:(MTKView*)view {
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) return;

    uint32_t w = uint32_t(drawable.texture.width);
    uint32_t h = uint32_t(drawable.texture.height);
    if (w == 0 || h == 0) return;
    [self ensureTextures:w height:h];

    uint64_t frame_sim_us = now_us();
    int cap = _baseFpsCap.load(std::memory_order_relaxed);
    uint64_t base_period_us = (cap > 0) ? (1000000ULL / uint64_t(cap)) : 0;

    // Simulate slow game frame cadence when Extra Frames is OFF or when pacing base frames
    bool frozen = _cfg.freeze_frame.load(std::memory_order_relaxed);
    bool should_render_base = !frozen || !_frozenValid;
    if (should_render_base && base_period_us > 0 && _lastBaseFrameUs != 0) {
        uint64_t elapsed = frame_sim_us - _lastBaseFrameUs;
        if (elapsed < base_period_us) {
            if (_cfg.extra_fps.load() > 0) {
                return; // Extra Frames overlay handles intermediate frames!
            }
            // Wait to accurately emulate a low-FPS GPU/CPU bound game frame
            std::this_thread::sleep_for(std::chrono::microseconds(base_period_us - elapsed));
            frame_sim_us = now_us();
        }
    }

    // Read mouse at game simulation start (OLD input — simulates game frame latency!)
    int64_t sim_mx = 0, sim_my = 0;
    uint64_t sim_seq = _input.latest_mouse(sim_mx, sim_my);
    _input.mark_game_consumed(sim_seq);

    float time_sec = float(frame_sim_us - _startUs) * 1e-6f;
    float aspect   = float(w) / float(h);
    simd::float4x4 proj = make_perspective_rh(75.0f * 3.14159265f / 180.0f, aspect, 0.05f, 500.0f, true);

    // Draw Ahead: predict render camera forward slightly using mouse velocity over last 5ms
    double lead_x = 0.0, lead_y = 0.0;
    float ahead = _cfg.draw_ahead.load(std::memory_order_relaxed);
    if (ahead > 0.01f && _cfg.enabled.load(std::memory_order_relaxed) && !frozen) {
        double vx = 0.0, vy = 0.0;
        _input.mouse_velocity(vx, vy, 5000);
        double reach_s = double(base_period_us > 0 ? base_period_us : 8000ULL) * 1e-6 * double(ahead);
        lead_x = vx * reach_s;
        lead_y = vy * reach_s;
    }

    int curIdx  = _ringIdx & 1;
    int prevIdx = (curIdx + 1) & 1;
    simd::float4x4 rendered_w2v = _frozenW2V;
    simd::float4x4 rendered_v2c = proj;

    id<MTLCommandBuffer> cmd = [_queue commandBuffer];
    cmd.label = @"Lab.MainFrame";

    if (should_render_base) {
        _lastBaseFrameUs = frame_sim_us;
        _gameMouseX = sim_mx;
        _gameMouseY = sim_my;

        double draw_yaw   = -double(sim_mx + lead_x) * _sensRadPerCount;
        double draw_pitch = std::clamp(-double(sim_my + lead_y) * _sensRadPerCount, -1.35, 1.35);
        _gameYaw   = draw_yaw;
        _gamePitch = draw_pitch;

        Axes base{};
        Axes drawn = turned_about_up(base, draw_yaw, draw_pitch, {0, 1, 0});
        rendered_w2v = make_world_to_view_rh(drawn, _eyePos);
        rendered_v2c = proj;

        if (frozen && !_frozenValid) {
            _frozenValid  = true;
            _frozenW2V    = rendered_w2v;
            _frozenV2C    = rendered_v2c;
            _frozenMouseX = sim_mx;
            _frozenMouseY = sim_my;
        }

        // Render 3D Cyberpunk neon city scene into _sceneColour[curIdx] + reversed-Z _sceneDepth
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture     = _sceneColour[curIdx];
        rpd.colorAttachments[0].loadAction  = MTLLoadActionClear;
        rpd.colorAttachments[0].clearColor  = MTLClearColorMake(0.03, 0.04, 0.08, 1.0);
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.depthAttachment.texture         = _sceneDepth;
        rpd.depthAttachment.loadAction      = MTLLoadActionClear;
        rpd.depthAttachment.clearDepth      = 0.0; // Reversed-Z far = 0.0
        rpd.depthAttachment.storeAction     = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> renc = [cmd renderCommandEncoderWithDescriptor:rpd];
        [renc setRenderPipelineState:_scenePSO];
        [renc setDepthStencilState:_depthState];
        [renc setVertexBuffer:_cubeVB offset:0 atIndex:0];

        simd::float4x4 vp = simd_mul(rendered_v2c, rendered_w2v);

        auto draw_box = [&](simd::float4x4 model, simd::float4 tint, float is_vm) {
            LabSceneUniforms u{vp, model, tint, time_sec, is_vm, 0, 0};
            [renc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:36];
        };

        // Ground plane
        draw_box(make_trs(0, -0.5f, 0, 120, 1, 120), simd::float4{0.06f, 0.08f, 0.14f, 1}, 0.0f);

        // Ring of neon skyscraper towers
        for (int i = 0; i < 16; ++i) {
            float ang = float(i) * (6.2831853f / 16.0f);
            float dist = 22.0f + (i % 3) * 8.0f;
            float bh = 10.0f + float((i * 7) % 18);
            float bx = std::cos(ang) * dist;
            float bz = std::sin(ang) * dist;
            simd::float4 col = (i % 2 == 0) ? simd::float4{0.12f, 0.16f, 0.28f, 1}
                                            : simd::float4{0.22f, 0.10f, 0.24f, 1};
            draw_box(make_trs(bx, bh * 0.5f, bz, 4.0f, bh, 4.0f), col, 0.0f);
        }

        // Animated foreground pillars (for parallax & disocclusion testing)
        for (int i = -2; i <= 2; ++i) {
            float px = float(i) * 4.5f + std::sin(time_sec * 1.3f + float(i)) * 1.5f;
            draw_box(make_trs(px, 2.5f, 2.0f, 1.0f, 5.0f, 1.0f), simd::float4{0.85f, 0.20f, 0.40f, 1}, 0.0f);
        }

        // First-person viewmodel weapon block attached to camera at z = -0.45m (< 0.75m threshold!)
        {
            simd::float4x4 inv_view = simd_inverse(rendered_w2v);
            simd::float4x4 vm_local = make_trs(0.22f, -0.18f, -0.45f, 0.10f, 0.10f, 0.42f);
            draw_box(simd_mul(inv_view, vm_local), simd::float4{0.35f, 0.38f, 0.44f, 1}, 1.0f);
        }

        [renc endEncoding];

        // Render separate procedural HUD texture (crosshair + minimap + bars)
        LabHudUniforms hu{};
        hu.size[0] = w; hu.size[1] = h;
        hu.warp_enabled = _cfg.enabled.load() ? 1.0f : 0.0f;
        hu.time_sec     = time_sec;
        hu.base_fps     = _telemetry.base_fps.load();
        hu.shown_fps    = _telemetry.shown_fps.load();
        hu.game_lat_ms  = _telemetry.game_latency_ms.load();
        hu.warp_lat_ms  = _telemetry.warp_latency_ms.load();

        id<MTLComputeCommandEncoder> henc = [cmd computeCommandEncoder];
        [henc setComputePipelineState:_hudPSO];
        [henc setTexture:_uiTex atIndex:0];
        [henc setBytes:&hu length:sizeof(hu) atIndex:0];
        [henc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [henc endEncoding];

        _baseFrameCount++;
        uint64_t now = now_us();
        if (now - _fpsWindowUs >= 500000) {
            float bfps = float(_baseFrameCount) * 1e6f / float(now - _fpsWindowUs);
            _telemetry.base_fps.store(bfps);
            if (_cfg.extra_fps.load() == 0) _telemetry.shown_fps.store(bfps);
            _fpsWindowUs    = now;
            _baseFrameCount = 0;

            // Update window title with live telemetry
            dispatch_async(dispatch_get_main_queue(), ^{
                self.window.title = [NSString stringWithFormat:
                    @"MetalWarpLab | Warp:%s | Base:%.0f FPS | Shown:%.0f FPS | GPU:%.2fms | LateLatch:%.0fus | Extra:%d | Ahead:%.2f | Delay:%dms | Blur:%.1f%s",
                    self->_cfg.enabled.load() ? "ON" : "OFF",
                    self->_telemetry.base_fps.load(),
                    self->_telemetry.shown_fps.load(),
                    self->_telemetry.gpu_warp_ms.load(),
                    self->_telemetry.late_latch_avg_us.load(),
                    self->_cfg.extra_fps.load(),
                    self->_cfg.draw_ahead.load(),
                    self->_cfg.input_delay_ms.load(),
                    self->_cfg.edge_blur.load(),
                    self->_cfg.freeze_frame.load() ? " [FROZEN]" : ""];
            });
        }
    }

    // Build initial & late-latched warp matrices (capture strictly by value for async MTLSharedEvent callback!)
    bool    cap_frozen   = frozen;
    int64_t cap_ref_x    = frozen ? _frozenMouseX : sim_mx;
    int64_t cap_ref_y    = frozen ? _frozenMouseY : sim_my;
    double  cap_lead_x   = frozen ? 0.0 : lead_x;
    double  cap_lead_y   = frozen ? 0.0 : lead_y;
    bool    cap_has_prev = _hasPrev;
    simd::float4x4 cap_prev_w2v = _prevW2V;
    simd::float4x4 cap_prev_v2c = _prevV2C;
    simd::float4x4 cap_rend_w2v = rendered_w2v;
    simd::float4x4 cap_rend_v2c = rendered_v2c;
    double  cap_sens     = _sensRadPerCount;
    RawInputCapture* cap_input = &_input;
    Config*          cap_cfg   = &_cfg;

    auto make_mats = [cap_input, cap_cfg, cap_ref_x, cap_ref_y, cap_lead_x, cap_lead_y,
                      cap_has_prev, cap_prev_w2v, cap_prev_v2c, cap_rend_w2v, cap_rend_v2c,
                      cap_sens](WarpMatricesGPU& out_m, uint64_t /*wake_us*/) -> bool {
        int64_t cur_mx = 0, cur_my = 0;
        int delay = cap_cfg->input_delay_ms.load(std::memory_order_relaxed);
        if (delay > 0) cap_input->mouse_at_time(now_us() - uint64_t(delay) * 1000ULL, cur_mx, cur_my);
        else           cap_input->latest_mouse(cur_mx, cur_my);

        // Subtract Draw Ahead lead that was already baked into rendered_w2v
        double rem_x = double(cur_mx - cap_ref_x) - cap_lead_x;
        double rem_y = double(cur_my - cap_ref_y) - cap_lead_y;
        float dyaw   = float(rem_x * cap_sens);
        float dpitch = float(rem_y * cap_sens);

        simd::float4x4 target_w2v = rotate_view_matrix(cap_rend_w2v, dyaw, dpitch, true);
        simd::float4x4 target_v2c = zoom_out_projection(cap_rend_v2c, cap_cfg->zoom_out_deg.load(std::memory_order_relaxed));

        build_warp_matrices(out_m, target_w2v, target_v2c, cap_rend_w2v, cap_rend_v2c,
                            cap_has_prev ? &cap_prev_w2v : nullptr,
                            cap_has_prev ? &cap_prev_v2c : nullptr);
        return true;
    };
    (void)cap_frozen;

    bool warp_on = _cfg.enabled.load(std::memory_order_relaxed);
    id<MTLTexture> displayTex = _sceneColour[curIdx];

    if (warp_on) {
        WarpMatricesGPU init_mats{};
        make_mats(init_mats, now_us());

        id<MTLBuffer> mat_buf = _lateLatch.arm_and_encode(
            cmd, init_mats, make_mats,
            &_telemetry,
            _cfg.late_latch_enabled.load(std::memory_order_relaxed));

        WarpRequest req{};
        req.colour           = _sceneColour[curIdx];
        req.depth            = _sceneDepth;
        req.output           = _warpedOut;
        req.prev_colour      = _hasPrev ? _sceneColour[prevIdx] : nil;
        req.ui_or_backbuf    = _uiTex;
        req.hud_mode         = HudMode::SeparateStraight;
        req.matrix_buffer    = mat_buf;
        req.depth_inverted   = true;
        req.near_plane       = 0.05f;
        req.viewmodel_metres = _cfg.viewmodel_metres.load(std::memory_order_relaxed);
        req.pure_rotation    = false;
        req.edge_blur        = _cfg.edge_blur.load(std::memory_order_relaxed);
        req.debug_black      = _cfg.debug_black_holes.load(std::memory_order_relaxed);

        _warpEngine.encode(cmd, req);
        displayTex = _warpedOut;
    } else {
        // When Warp is OFF, still composite HUD over unwarped scene for apples-to-apples comparison
        WarpMatricesGPU id_mats{};
        id_mats.to_drawn = id_mats.from_drawn = id_mats.to_prev = matrix_identity_float4x4;
        WarpRequest req{};
        req.colour           = _sceneColour[curIdx];
        req.depth            = _sceneDepth;
        req.output           = _warpedOut;
        req.ui_or_backbuf    = _uiTex;
        req.hud_mode         = HudMode::SeparateStraight;
        req.matrices         = id_mats;
        req.depth_inverted   = true;
        req.near_plane       = 0.05f;
        req.viewmodel_metres = 0.0f;
        req.pure_rotation    = true;
        _warpEngine.encode(cmd, req);
        displayTex = _warpedOut;
    }

    // Blit final texture to MTKView drawable
    MTLRenderPassDescriptor* brpd = [MTLRenderPassDescriptor renderPassDescriptor];
    brpd.colorAttachments[0].texture     = drawable.texture;
    brpd.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
    brpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> benc = [cmd renderCommandEncoderWithDescriptor:brpd];
    [benc setRenderPipelineState:_blitPSO];
    [benc setFragmentTexture:displayTex atIndex:0];
    [benc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [benc endEncoding];

    [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        self->_telemetry.gpu_warp_ms.store(float(ms), std::memory_order_relaxed);
    }];

    [cmd presentDrawable:drawable];
    [cmd commit];

    // Publish latest completed frame to Extra Frames overlay when active
    if (should_render_base) {
        ExtraFrameSnapshot snap{};
        snap.colour         = _sceneColour[curIdx];
        snap.depth          = _sceneDepth;
        snap.prev_colour    = _hasPrev ? _sceneColour[prevIdx] : nil;
        snap.ui_or_backbuf  = _uiTex;
        snap.hud_mode       = HudMode::SeparateStraight;
        snap.depth_inverted = true;
        snap.near_plane     = 0.05f;
        snap.rendered_w2v   = rendered_w2v;
        snap.rendered_v2c   = rendered_v2c;
        snap.prev_w2v       = _prevW2V;
        snap.prev_v2c       = _prevV2C;
        snap.has_prev       = _hasPrev;
        snap.captured_us    = frame_sim_us;
        _extraOverlay.publish_frame(snap);

        _prevW2V = rendered_w2v;
        _prevV2C = rendered_v2c;
        _hasPrev = true;
        _ringIdx++;
    }
}

- (void)applicationWillTerminate:(NSNotification*)note {
    _extraOverlay.shutdown();
    _input.stop();
    _lateLatch.shutdown();
    _warpEngine.shutdown();
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return YES;
}
@end

int main(int argc, const char* argv[]) {
    (void)argc; (void)argv;
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        LabAppDelegate* del = [[LabAppDelegate alloc] init];
        app.delegate = del;
        [app run];
    }
    return 0;
}
