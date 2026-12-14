#import "core/extra_frames.h"
#import "embedded_shaders.h"

#import <pthread.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

namespace fw {

struct ExtraFramesOverlay::Impl {
    id<MTLDevice>              device     = nil;
    id<MTLCommandQueue>        queue      = nil;
    id<MTLRenderPipelineState> blit_pso   = nil;
    __weak NSWindow*           host_win   = nil;
    __weak CAMetalLayer*       game_layer = nil;
    NSWindow*                  overlay    = nil;
    CAMetalLayer*              layer      = nil;
    MTLPixelFormat             pixel_fmt  = MTLPixelFormatRGBA16Float;
    id                         resign_obs = nil;
    Config*                    cfg        = nullptr;
    Telemetry*                 telemetry  = nullptr;

    MetalWarpEngine            warp_engine;
    id<MTLTexture>             out_tex    = nil;
    uint32_t                   out_w      = 0;
    uint32_t                   out_h      = 0;

    std::mutex                 snap_mtx;
    ExtraFrameSnapshot         latest_snap;
    bool                       has_snap   = false;
    ExtraAimCallback           aim_cb;

    std::atomic<bool>          running{false};
    std::atomic<bool>          visible{false};
    std::atomic<uint64_t>      last_sync_us{0};
    std::thread                worker;

    void worker_loop();
};

ExtraFramesOverlay::ExtraFramesOverlay() : impl_(new Impl()) {}

ExtraFramesOverlay::~ExtraFramesOverlay() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool ExtraFramesOverlay::init(id<MTLDevice> device, NSWindow* host_window, Config* cfg, Telemetry* telemetry,
                              CAMetalLayer* game_layer) {
    if (!device || !cfg) return false;
    impl_->device     = device;
    impl_->host_win   = host_window;
    impl_->game_layer = game_layer;
    impl_->cfg        = cfg;
    impl_->telemetry  = telemetry;
    impl_->pixel_fmt  = (game_layer && game_layer.pixelFormat != MTLPixelFormatInvalid)
                            ? game_layer.pixelFormat : MTLPixelFormatRGBA16Float;
    impl_->queue      = [device newCommandQueue];
    impl_->queue.label = @"FrameWarp.ExtraQueue";

    if (!impl_->warp_engine.init(device)) {
        return false;
    }

    // Build simple blit PSO matching the game's EXACT CAMetalLayer pixelFormat (preserves HDR/PQ/EDR!)
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:fw_shaders::k_lab_scene_metal];
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (!lib) return false;

    MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.vertexFunction   = [lib newFunctionWithName:@"lab_blit_vs"];
    rpd.fragmentFunction = [lib newFunctionWithName:@"lab_blit_fs"];
    rpd.colorAttachments[0].pixelFormat = impl_->pixel_fmt;
    impl_->blit_pso = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!impl_->blit_pso) return false;

    // Create click-through borderless overlay window ASYNCHRONOUSLY on main thread
    // (NEVER dispatch_sync from render thread — that deadlocks when main thread waits on present!)
    Impl* impl_ptr = impl_;
    auto create_window = ^{
        NSWindow* host = impl_ptr->host_win;
        if (!host) {
            CGFloat bestArea = 0;
            for (NSWindow* w in [NSApp windows]) {
                if (!w.isVisible || [w isKindOfClass:[NSPanel class]]) continue;
                CGFloat area = w.frame.size.width * w.frame.size.height;
                if (area > bestArea) { bestArea = area; host = w; }
            }
            impl_ptr->host_win = host;
        }
        if (!host) return;

        NSRect contentRect = [host contentRectForFrameRect:host.frame];
        NSWindow* win = [[NSWindow alloc] initWithContentRect:contentRect
                                                    styleMask:NSWindowStyleMaskBorderless
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        win.opaque = YES;
        win.backgroundColor = [NSColor blackColor];
        win.ignoresMouseEvents = YES;
        win.hasShadow = NO;
        win.hidesOnDeactivate = YES;
        win.level = host.level + 1;
        win.collectionBehavior = NSWindowCollectionBehaviorFullScreenAuxiliary |
                                 NSWindowCollectionBehaviorTransient;

        NSView* view = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, contentRect.size.width, contentRect.size.height)];

        CAMetalLayer* ml = [CAMetalLayer layer];
        ml.name = @"FrameWarp.ExtraLayer";
        ml.device = device;
        ml.pixelFormat = impl_ptr->pixel_fmt;
        // Mirror Cyberpunk's exact HDR colorspace, EDR flag, and EDR metadata so HDR NEVER looks washed out!
        CAMetalLayer* gl = impl_ptr->game_layer;
        if (gl) {
            ml.wantsExtendedDynamicRangeContent = gl.wantsExtendedDynamicRangeContent;
            if (gl.colorspace) ml.colorspace = gl.colorspace;
            if (@available(macOS 10.15, *)) {
                ml.EDRMetadata = gl.EDRMetadata;
            }
        } else {
            ml.wantsExtendedDynamicRangeContent = YES;
        }
        ml.framebufferOnly = NO;
        ml.maximumDrawableCount = 2;
        ml.displaySyncEnabled = NO;
        ml.contentsScale = host.backingScaleFactor;
        ml.frame = view.bounds;
        ml.drawableSize = CGSizeMake(contentRect.size.width * ml.contentsScale,
                                     contentRect.size.height * ml.contentsScale);
        view.layer = ml;
        view.wantsLayer = YES;
        win.contentView = view;

        // Immediately hide overlay on Cmd+Tab / app deactivation
        impl_ptr->resign_obs = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSApplicationDidResignActiveNotification
                        object:nil
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(NSNotification* /*note*/) {
                        impl_ptr->visible.store(false, std::memory_order_relaxed);
                        if (win.isVisible) [win orderOut:nil];
                    }];

        impl_ptr->overlay = win;
        impl_ptr->layer   = ml;
    };

    if ([NSThread isMainThread]) {
        create_window();
    } else {
        dispatch_async(dispatch_get_main_queue(), create_window);
    }

    impl_->running.store(true, std::memory_order_release);
    impl_->worker = std::thread([this]() { impl_->worker_loop(); });
    return true;
}

void ExtraFramesOverlay::shutdown() {
    if (!impl_->running.exchange(false, std::memory_order_acq_rel)) return;
    if (impl_->worker.joinable()) impl_->worker.join();

    if (impl_->resign_obs) {
        [[NSNotificationCenter defaultCenter] removeObserver:impl_->resign_obs];
        impl_->resign_obs = nil;
    }
    NSWindow* win = impl_->overlay;
    impl_->overlay = nil;
    impl_->layer   = nil;
    if (win) {
        auto close_win = ^{ [win orderOut:nil]; [win close]; };
        if ([NSThread isMainThread]) close_win();
        else dispatch_async(dispatch_get_main_queue(), close_win);
    }

    impl_->warp_engine.shutdown();
    impl_->out_tex  = nil;
    impl_->blit_pso = nil;
    impl_->queue    = nil;
    impl_->device   = nil;
}

void ExtraFramesOverlay::publish_frame(const ExtraFrameSnapshot& snap) {
    std::lock_guard<std::mutex> lk(impl_->snap_mtx);
    impl_->latest_snap = snap;
    impl_->has_snap    = (snap.colour != nil && snap.depth != nil);
}

void ExtraFramesOverlay::set_aim_callback(ExtraAimCallback cb) {
    std::lock_guard<std::mutex> lk(impl_->snap_mtx);
    impl_->aim_cb = std::move(cb);
}

void ExtraFramesOverlay::sync_with_host_window(bool want_visible) {
    bool prev_vis = impl_->visible.exchange(want_visible, std::memory_order_relaxed);
    uint64_t now = now_us();
    uint64_t last = impl_->last_sync_us.load(std::memory_order_relaxed);
    if (prev_vis == want_visible && (now - last) < 250000ULL) return;
    impl_->last_sync_us.store(now, std::memory_order_relaxed);

    NSWindow* host = impl_->host_win;
    NSWindow* ov   = impl_->overlay;
    CAMetalLayer* ml = impl_->layer;
    if (!host || !ov || !ml) return;

    auto update_ui = ^{
        if (!want_visible || ![NSApp isActive]) {
            if (ov.isVisible) [ov orderOut:nil];
            return;
        }
        NSRect rect = [host contentRectForFrameRect:host.frame];
        if (!NSEqualRects(ov.frame, rect)) {
            [ov setFrame:rect display:NO];
            ov.contentView.frame = NSMakeRect(0, 0, rect.size.width, rect.size.height);
            CGFloat scale = host.backingScaleFactor;
            ml.contentsScale = scale;
            ml.frame = ov.contentView.bounds;
            ml.drawableSize = CGSizeMake(rect.size.width * scale, rect.size.height * scale);
        }
        if (!ov.isVisible) {
            // Do NOT attach as childWindow (avoids tainting Cyberpunk's Fullscreen Space window group!)
            ov.level = host.level + 1;
            [ov orderFront:nil];
        }
    };

    if ([NSThread isMainThread]) update_ui();
    else dispatch_async(dispatch_get_main_queue(), update_ui);
}

bool ExtraFramesOverlay::active() const {
    return impl_->visible.load(std::memory_order_relaxed);
}

void ExtraFramesOverlay::Impl::worker_loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    pthread_setname_np("FrameWarp.ExtraFrames");

    uint64_t fps_window_us = now_us();
    uint64_t fps_frames    = 0;

    while (running.load(std::memory_order_acquire)) {
        int target_fps = cfg->extra_fps.load(std::memory_order_relaxed);
        bool show = visible.load(std::memory_order_relaxed) && target_fps > 0 && cfg->enabled.load(std::memory_order_relaxed);
        if (!show) {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            continue;
        }

        ExtraFrameSnapshot snap;
        ExtraAimCallback   cb;
        {
            std::lock_guard<std::mutex> lk(snap_mtx);
            if (!has_snap || !aim_cb) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            snap = latest_snap;
            cb   = aim_cb;
        }

        uint64_t frame_start = now_us();

        @autoreleasepool {
            CAMetalLayer* active_layer = layer;
            if (!active_layer) {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
                continue;
            }
            id<CAMetalDrawable> drawable = [active_layer nextDrawable];
            if (!drawable) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            uint32_t w = uint32_t(snap.colour.width);
            uint32_t h = uint32_t(snap.colour.height);
            if (!out_tex || out_w != w || out_h != h) {
                MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel_fmt
                                                                                             width:w
                                                                                            height:h
                                                                                         mipmapped:NO];
                d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                d.storageMode = MTLStorageModePrivate;
                out_tex = [device newTextureWithDescriptor:d];
                out_w = w; out_h = h;
            }

            simd::float4x4 target_w2v = snap.rendered_w2v;
            simd::float4x4 target_v2c = snap.rendered_v2c;
            bool pure_rot = true;
            cb(snap, target_w2v, target_v2c, pure_rot);

            float zoom = cfg->zoom_out_deg.load(std::memory_order_relaxed);
            if (zoom > 0.01f) {
                target_v2c = zoom_out_projection(target_v2c, zoom);
            }

            WarpMatricesGPU mats{};
            build_warp_matrices(
                mats, target_w2v, target_v2c,
                snap.rendered_w2v, snap.rendered_v2c,
                snap.has_prev ? &snap.prev_w2v : nullptr,
                snap.has_prev ? &snap.prev_v2c : nullptr);

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            // Sentinel label tells hook_present_drawable NOT to double-warp or pop game FIFO!
            cmd.label = @"FrameWarp.ExtraPresent";

            WarpRequest req{};
            req.colour           = snap.colour;
            req.depth            = snap.depth;
            req.output           = out_tex;
            req.prev_colour      = snap.has_prev ? snap.prev_colour : nil;
            req.ui_or_backbuf    = snap.ui_or_backbuf;
            req.hud_mode         = snap.hud_mode;
            req.hud_pq_scale     = snap.hud_pq_scale;
            req.matrices         = mats;
            req.depth_inverted   = snap.depth_inverted;
            req.near_plane       = snap.near_plane;
            req.viewmodel_metres = cfg->viewmodel_metres.load(std::memory_order_relaxed);
            req.pure_rotation    = pure_rot;
            req.edge_blur        = cfg->edge_blur.load(std::memory_order_relaxed);
            req.debug_black      = cfg->debug_black_holes.load(std::memory_order_relaxed);

            warp_engine.encode(cmd, req);

            // Blit warped output onto overlay drawable
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture     = drawable.texture;
            rpd.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

            id<MTLRenderCommandEncoder> renc = [cmd renderCommandEncoderWithDescriptor:rpd];
            [renc setRenderPipelineState:blit_pso];
            [renc setFragmentTexture:out_tex atIndex:0];
            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [renc endEncoding];

            [cmd presentDrawable:drawable];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        fps_frames++;
        if (telemetry) {
            telemetry->extra_frames_shown.fetch_add(1, std::memory_order_relaxed);
            uint64_t now = now_us();
            if (now - fps_window_us >= 500000) {
                float fps = float(fps_frames) * 1e6f / float(now - fps_window_us);
                telemetry->shown_fps.store(fps, std::memory_order_relaxed);
                fps_window_us = now;
                fps_frames    = 0;
            }
        }

        // Frame pacing to requested extra_fps (unless >= 500 -> uncapped)
        if (target_fps > 0 && target_fps < 500) {
            uint64_t period_us = 1000000ULL / uint64_t(target_fps);
            uint64_t elapsed   = now_us() - frame_start;
            if (elapsed < period_us) {
                std::this_thread::sleep_for(std::chrono::microseconds(period_us - elapsed));
            }
        }
    }
}

} // namespace fw
