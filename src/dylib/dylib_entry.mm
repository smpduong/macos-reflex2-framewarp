// Injectable Entry Point (`libMetalFrameWarp.dylib`) for Cyberpunk 2077 (and MetalFX macOS games).
// Installs:
//   1. Real-time 1000Hz CGEventTap (macOS accelerated) + IOHIDManager (raw + hotkeys) + GameController capture
//   2. MetalFX + MTLCommandBuffer + CAMetalLayer Frame Warp hooks + Zero-Window GPU OSD
//   3. Phase 4 Cyberpunk 2077 ARM64 native Draw Ahead / Look Code / Gun Held Still hooks (triple fail-closed)
//   4. On-demand floating Settings Menu (F9 / Ctrl+Opt+M) — ZERO AppKit windows exist during normal gameplay,
//      so Cmd+Tab, Fullscreen Spaces, Dock switching, and 360-degree mouse lock remain 100% native!

#import <Cocoa/Cocoa.h>
#import <Foundation/Foundation.h>
#import <IOKit/hid/IOHIDUsageTables.h>
#import <CoreGraphics/CoreGraphics.h>

#include "core/config.h"
#include "core/input_hid.h"
#include "dylib/cp2077_arm64.h"
#include "dylib/metal_hooks.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/mach_time.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace fw;

static Config*              g_cfg       = nullptr;
static Telemetry*           g_telemetry = nullptr;
static RawInputCapture*     g_input     = nullptr;
static CyberpunkARM64Hooks* g_cp_hooks  = nullptr;

@interface FrameWarpHudController : NSObject <NSWindowDelegate>
@property (nonatomic, strong) NSPanel*     menuWindow;
@property (nonatomic, strong) NSTextField* statusLabel;
@property (nonatomic, strong) NSTimer*     updateTimer;
@end

@implementation FrameWarpHudController {
    NSButton* _chkEnabled;
    NSButton* _chkFG;
    NSButton* _chkHudPreserve;
    NSButton* _chkLowLatQueue;
    NSButton* _chkMatchAccel;
    NSButton* _chkLateLatch;
    NSButton* _chkFreeze;
    NSButton* _chkBlack;
    NSSlider* _sldExtra;
    NSSlider* _sldAhead;
    NSSlider* _sldDelay;
    NSSlider* _sldBlur;
    NSSlider* _sldVm;
    NSSlider* _sldZoom;
    NSSlider* _sldSens;
    NSTextField* _valExtra;
    NSTextField* _valAhead;
    NSTextField* _valDelay;
    NSTextField* _valBlur;
    NSTextField* _valVm;
    NSTextField* _valZoom;
    NSTextField* _valSens;
    BOOL _menuUnlockedCursor;
}

- (NSWindow*)findGameWindow {
    NSWindow* best = nil;
    CGFloat bestArea = 0;
    for (NSWindow* w in [NSApp windows]) {
        if (w == _menuWindow) continue;
        if (!w.isVisible || [w isKindOfClass:[NSPanel class]]) continue;
        CGFloat area = w.frame.size.width * w.frame.size.height;
        if (area > bestArea) {
            bestArea = area;
            best = w;
        }
    }
    return best;
}

- (void)buildMenuWindow {
    if (_menuWindow) return;

    NSRect mRect = NSMakeRect(40, 220, 410, 532);
    NSWindow* gw = [self findGameWindow];
    if (gw) {
        NSRect gf = gw.frame;
        mRect.origin.x = gf.origin.x + 40;
        mRect.origin.y = gf.origin.y + std::max<CGFloat>(60.0, gf.size.height - mRect.size.height - 96);
    }

    _menuWindow = [[NSPanel alloc] initWithContentRect:mRect
                                             styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                        NSWindowStyleMaskUtilityWindow | NSWindowStyleMaskHUDWindow |
                                                        NSWindowStyleMaskNonactivatingPanel)
                                               backing:NSBackingStoreBuffered
                                                 defer:NO];
    _menuWindow.title = @"macOS Reflex 2 Frame Warp (F9 / Ctrl+Opt+M)";
    _menuWindow.delegate = self;
    _menuWindow.releasedWhenClosed = NO;
    _menuWindow.hidesOnDeactivate = YES;
    _menuWindow.floatingPanel = YES;
    _menuWindow.level = NSFloatingWindowLevel;
    _menuWindow.collectionBehavior = NSWindowCollectionBehaviorFullScreenAuxiliary |
                                     NSWindowCollectionBehaviorTransient;

    NSView* cv = _menuWindow.contentView;
    CGFloat y = 482;

    auto addCheck = [&](NSString* title, BOOL initial, SEL action) -> NSButton* {
        NSButton* b = [NSButton checkboxWithTitle:title target:self action:action];
        b.frame = NSMakeRect(16, y, 368, 22);
        b.state = initial ? NSControlStateValueOn : NSControlStateValueOff;
        [cv addSubview:b];
        y -= 26;
        return b;
    };

    auto addSlider = [&](NSString* title, double minV, double maxV, double initV, SEL action,
                         NSTextField* __strong* valOut) -> NSSlider* {
        NSTextField* lbl = [NSTextField labelWithString:title];
        lbl.frame = NSMakeRect(16, y, 130, 18);
        lbl.font = [NSFont systemFontOfSize:11.5];
        [cv addSubview:lbl];

        NSSlider* sl = [NSSlider sliderWithValue:initV minValue:minV maxValue:maxV target:self action:action];
        sl.frame = NSMakeRect(148, y - 2, 165, 22);
        [cv addSubview:sl];

        NSTextField* vl = [NSTextField labelWithString:[NSString stringWithFormat:@"%.2f", initV]];
        vl.frame = NSMakeRect(318, y, 60, 18);
        vl.font = [NSFont monospacedDigitSystemFontOfSize:11 weight:NSFontWeightRegular];
        vl.alignment = NSTextAlignmentRight;
        [cv addSubview:vl];
        if (valOut) *valOut = vl;

        y -= 28;
        return sl;
    };

    _chkEnabled     = addCheck(@"Enable Frame Warp (F10 / Ctrl+Opt+W)", g_cfg->enabled.load(), @selector(onControlsChanged:));
    _chkFG          = addCheck(@"Warp MetalFX Frame Interpolation (2x FG)", g_cfg->fg_warp_enabled.load(), @selector(onControlsChanged:));
    _chkHudPreserve = addCheck(@"Pin HUD (HUDless Isolation — Fixes Drag/Ghost)", g_cfg->hud_preserve.load(), @selector(onControlsChanged:));
    _chkLowLatQueue = addCheck(@"Low-Latency Swapchain (2 Drawables)", g_cfg->low_latency_queue.load(), @selector(onControlsChanged:));
    _chkMatchAccel  = addCheck(@"Match macOS Mouse Accel (CGEventTap)", g_cfg->match_macos_accel.load(), @selector(onControlsChanged:));
    _chkLateLatch   = addCheck(@"Apple Silicon UMA Late-Latching Gate", g_cfg->late_latch_enabled.load(), @selector(onControlsChanged:));
    _chkFreeze      = addCheck(@"Advanced: Freeze Frame (Ctrl+Opt+F)", g_cfg->freeze_frame.load(), @selector(onControlsChanged:));
    _chkBlack       = addCheck(@"Advanced: Black Disocclusion Debug", g_cfg->debug_black_holes.load(), @selector(onControlsChanged:));

    y -= 6;
    _sldExtra = addSlider(@"Extra Frames FPS", 0, 240, g_cfg->extra_fps.load(), @selector(onControlsChanged:), &_valExtra);
    _sldAhead = addSlider(@"Draw Ahead (Opt+Up/Dn)", 0.0, 2.0, g_cfg->draw_ahead.load(), @selector(onControlsChanged:), &_valAhead);
    _sldDelay = addSlider(@"Input Delay (ms)", 0, 50, g_cfg->input_delay_ms.load(), @selector(onControlsChanged:), &_valDelay);
    _sldBlur  = addSlider(@"Edge Blur", 0.0, 2.0, g_cfg->edge_blur.load(), @selector(onControlsChanged:), &_valBlur);
    _sldVm    = addSlider(@"Viewmodel Mask (m)", 0.0, 1.5, g_cfg->viewmodel_metres.load(), @selector(onControlsChanged:), &_valVm);
    _sldZoom  = addSlider(@"Zoom Out (deg)", 0.0, 70.0, g_cfg->zoom_out_deg.load(), @selector(onControlsChanged:), &_valZoom);
    _sldSens  = addSlider(@"Mouse Sens Scale", 0.1, 4.0, get_manual_sensitivity_scale(), @selector(onControlsChanged:), &_valSens);

    _statusLabel = [NSTextField labelWithString:@"Path: waiting..."];
    _statusLabel.frame = NSMakeRect(16, 12, 368, 56);
    _statusLabel.font = [NSFont monospacedSystemFontOfSize:10.5 weight:NSFontWeightRegular];
    _statusLabel.maximumNumberOfLines = 3;
    [cv addSubview:_statusLabel];
}

- (void)destroyMenuWindowAndRestoreMouse:(BOOL)restoreMouse {
    if (_menuWindow) {
        [_menuWindow orderOut:nil];
        [_menuWindow close];
        _menuWindow = nil;
    }
    if (_menuUnlockedCursor) {
        _menuUnlockedCursor = NO;
        // Restore BOTH 360-degree mouse lock AND hidden cursor state so Frame Warp resumes immediately!
        if (restoreMouse && [NSApp isActive]) {
            CGAssociateMouseAndMouseCursorPosition(false);
            CGDisplayHideCursor(kCGDirectMainDisplay);
            [NSCursor hide];
        }
    }
}

- (void)windowWillClose:(NSNotification*)note {
    if (note.object == _menuWindow) {
        _menuWindow = nil;
        if (_menuUnlockedCursor) {
            _menuUnlockedCursor = NO;
            if ([NSApp isActive]) {
                CGAssociateMouseAndMouseCursorPosition(false);
                CGDisplayHideCursor(kCGDirectMainDisplay);
                [NSCursor hide];
            }
        }
    }
}

- (void)setMenuVisible:(BOOL)show {
    if (show) {
        [self buildMenuWindow];
        // Never call addChildWindow: on Cyberpunk's fullscreen window (keeps macOS Spaces/Cmd+Tab clean!)
        [_menuWindow orderFront:nil];
        // Only unlock/show cursor if Cyberpunk was actually in locked-mouse gameplay (not already paused!)
        if (is_cursor_hidden()) {
            CGAssociateMouseAndMouseCursorPosition(true);
            CGDisplayShowCursor(kCGDirectMainDisplay);
            [NSCursor unhide];
            _menuUnlockedCursor = YES;
        } else {
            _menuUnlockedCursor = NO;
        }
        [self refreshTelemetry:nil];
        fprintf(stderr, "[FrameWarp] Hotkey: Menu opened (unlocked_gameplay_cursor=%d)\n", _menuUnlockedCursor ? 1 : 0);
    } else {
        [self destroyMenuWindowAndRestoreMouse:YES];
        fprintf(stderr, "[FrameWarp] Hotkey: Menu closed\n");
    }
}

- (void)onAppResignActive:(NSNotification*)note {
    (void)note;
    // Destroy menu panel completely before app deactivation so ZERO panels can hijack Cmd+Tab / Spaces!
    [self destroyMenuWindowAndRestoreMouse:NO];
}

- (void)setupUI {
    // ZERO NSWindow / NSPanel created at startup! OSD is drawn directly on GPU inside backbuf,
    // and Settings Menu is created strictly on-demand when pressing F9 / Ctrl+Opt+M.
    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(onAppResignActive:)
                                                 name:NSApplicationDidResignActiveNotification
                                               object:nil];

    // Raw IOHIDManager keyboard hotkeys (works even when Cyberpunk grabs fullscreen input!)
    __weak FrameWarpHudController* weakSelf = self;
    if (g_input) {
        g_input->set_hotkey_callback([weakSelf](const HotkeyEvent& ev) {
            bool combo = ev.ctrl && ev.opt;
            uint32_t u = ev.hid_usage;
            bool handled = (u == kHIDUsage_KeyboardF10 || u == kHIDUsage_KeyboardF9 ||
                            u == kHIDUsage_KeyboardF8 ||
                            (combo && (u == kHIDUsage_KeyboardW || u == kHIDUsage_KeyboardM ||
                                       u == kHIDUsage_KeyboardS ||
                                       u == kHIDUsage_KeyboardE || u == kHIDUsage_KeyboardF ||
                                       u == kHIDUsage_KeyboardB || u == kHIDUsage_KeyboardH ||
                                       u == kHIDUsage_KeyboardOpenBracket ||
                                       u == kHIDUsage_KeyboardCloseBracket || u == kHIDUsage_KeyboardUpArrow ||
                                       u == kHIDUsage_KeyboardDownArrow)));
            if (!handled) return;

            dispatch_async(dispatch_get_main_queue(), ^{
                FrameWarpHudController* s = weakSelf;
                if (!s || !g_cfg) return;
                if (u == kHIDUsage_KeyboardF10 || (combo && u == kHIDUsage_KeyboardW)) {
                    bool v = !g_cfg->enabled.load();
                    g_cfg->enabled.store(v);
                    if (s->_chkEnabled) s->_chkEnabled.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Frame Warp -> %s\n", v ? "ON" : "OFF");
                } else if (u == kHIDUsage_KeyboardF9 || (combo && u == kHIDUsage_KeyboardM)) {
                    [s setMenuVisible:(s.menuWindow == nil)];
                } else if (u == kHIDUsage_KeyboardF8 || (combo && u == kHIDUsage_KeyboardS)) {
                    trigger_frame_burst();
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Triggered 16-frame 90 FPS GPU burst snapshot!\n");
                } else if (combo && u == kHIDUsage_KeyboardE) {
                    int cur = g_cfg->extra_fps.load();
                    int nxt = (cur == 0) ? 120 : (cur == 120) ? 240 : 0;
                    g_cfg->extra_fps.store(nxt);
                    if (s->_sldExtra) s->_sldExtra.doubleValue = nxt;
                    if (s->_valExtra) s->_valExtra.stringValue = nxt > 0 ? [NSString stringWithFormat:@"%d", nxt] : @"OFF";
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Extra Frames -> %d\n", nxt);
                } else if (combo && u == kHIDUsage_KeyboardF) {
                    bool v = !g_cfg->freeze_frame.load();
                    g_cfg->freeze_frame.store(v);
                    if (s->_chkFreeze) s->_chkFreeze.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Freeze Frame -> %s\n", v ? "ON" : "OFF");
                } else if (combo && u == kHIDUsage_KeyboardH) {
                    bool v = !g_cfg->hud_preserve.load();
                    g_cfg->hud_preserve.store(v);
                    if (s->_chkHudPreserve) s->_chkHudPreserve.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: HUD Isolation -> %s\n", v ? "ON" : "OFF");
                } else if (combo && u == kHIDUsage_KeyboardB) {
                    bool v = !g_cfg->debug_black_holes.load();
                    g_cfg->debug_black_holes.store(v);
                    if (s->_chkBlack) s->_chkBlack.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Black Disocclusions -> %s\n", v ? "ON" : "OFF");
                } else if (combo && u == kHIDUsage_KeyboardOpenBracket) {
                    float v = std::max(0.0f, g_cfg->zoom_out_deg.load() - 10.0f);
                    g_cfg->zoom_out_deg.store(v);
                    if (s->_sldZoom) s->_sldZoom.doubleValue = v;
                    if (s->_valZoom) s->_valZoom.stringValue = [NSString stringWithFormat:@"%.0f°", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Zoom Out -> %.0f deg\n", v);
                } else if (combo && u == kHIDUsage_KeyboardCloseBracket) {
                    float v = std::min(70.0f, g_cfg->zoom_out_deg.load() + 10.0f);
                    g_cfg->zoom_out_deg.store(v);
                    if (s->_sldZoom) s->_sldZoom.doubleValue = v;
                    if (s->_valZoom) s->_valZoom.stringValue = [NSString stringWithFormat:@"%.0f°", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Zoom Out -> %.0f deg\n", v);
                } else if (combo && u == kHIDUsage_KeyboardUpArrow) {
                    float v = std::min(2.0f, g_cfg->draw_ahead.load() + 0.10f);
                    g_cfg->draw_ahead.store(v);
                    if (s->_sldAhead) s->_sldAhead.doubleValue = v;
                    if (s->_valAhead) s->_valAhead.stringValue = [NSString stringWithFormat:@"%.2f", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Draw Ahead -> %.2f\n", v);
                } else if (combo && u == kHIDUsage_KeyboardDownArrow) {
                    float v = std::max(0.0f, g_cfg->draw_ahead.load() - 0.10f);
                    g_cfg->draw_ahead.store(v);
                    if (s->_sldAhead) s->_sldAhead.doubleValue = v;
                    if (s->_valAhead) s->_valAhead.stringValue = [NSString stringWithFormat:@"%.2f", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Draw Ahead -> %.2f\n", v);
                }
            });
        });
    }

    // Periodic 2Hz status log & menu refresh (only updates UI if menu is open — zero AppKit calls otherwise!)
    _updateTimer = [NSTimer scheduledTimerWithTimeInterval:0.5
                                                    target:self
                                                  selector:@selector(refreshTelemetry:)
                                                  userInfo:nil
                                                   repeats:YES];
}

- (void)onControlsChanged:(id)sender {
    (void)sender;
    if (!_menuWindow) return;
    g_cfg->enabled.store(_chkEnabled.state == NSControlStateValueOn);
    g_cfg->fg_warp_enabled.store(_chkFG.state == NSControlStateValueOn);
    g_cfg->hud_preserve.store(_chkHudPreserve.state == NSControlStateValueOn);
    g_cfg->low_latency_queue.store(_chkLowLatQueue.state == NSControlStateValueOn);
    bool match_acc = (_chkMatchAccel.state == NSControlStateValueOn);
    g_cfg->match_macos_accel.store(match_acc);
    if (g_input) g_input->set_prefer_accel(match_acc);
    g_cfg->late_latch_enabled.store(_chkLateLatch.state == NSControlStateValueOn);
    g_cfg->freeze_frame.store(_chkFreeze.state == NSControlStateValueOn);
    g_cfg->debug_black_holes.store(_chkBlack.state == NSControlStateValueOn);

    int extra = int(_sldExtra.doubleValue / 30.0 + 0.5) * 30;
    g_cfg->extra_fps.store(extra);
    g_cfg->draw_ahead.store(float(_sldAhead.doubleValue));
    g_cfg->input_delay_ms.store(int(_sldDelay.doubleValue));
    g_cfg->edge_blur.store(float(_sldBlur.doubleValue));
    g_cfg->viewmodel_metres.store(float(_sldVm.doubleValue));
    g_cfg->zoom_out_deg.store(float(_sldZoom.doubleValue));
    set_manual_sensitivity_scale(_sldSens.doubleValue);

    _valExtra.stringValue = extra > 0 ? [NSString stringWithFormat:@"%d", extra] : @"OFF";
    _valAhead.stringValue = [NSString stringWithFormat:@"%.2f", _sldAhead.doubleValue];
    _valDelay.stringValue = [NSString stringWithFormat:@"%d ms", int(_sldDelay.doubleValue)];
    _valBlur.stringValue  = [NSString stringWithFormat:@"%.2f", _sldBlur.doubleValue];
    _valVm.stringValue    = [NSString stringWithFormat:@"%.2f m", _sldVm.doubleValue];
    _valZoom.stringValue  = [NSString stringWithFormat:@"%.0f°", _sldZoom.doubleValue];
    _valSens.stringValue  = [NSString stringWithFormat:@"%.2fx", _sldSens.doubleValue];
}

- (void)refreshTelemetry:(NSTimer*)timer {
    (void)timer;
    if (!g_cfg || !g_telemetry) return;
    HookRuntimeStatus st = get_hook_runtime_status();
    bool on = g_cfg->enabled.load();

    if (_menuWindow && _statusLabel) {
        _statusLabel.stringValue = [NSString stringWithFormat:
            @"Path: %s | Input: %s\nPresents:%llu FI:%llu Warped:%llu | Turning:%d\nCalib:(%.5f, %.5f) | ARM64 L:%d C:%d G:%d",
            st.active_path.c_str(),
            g_input ? g_input->mouse_source_name() : "none",
            (unsigned long long)st.presents_seen,
            (unsigned long long)st.fi_calls_seen,
            (unsigned long long)g_telemetry->frames_warped.load(),
            st.mouse_is_turning ? 1 : 0,
            st.calib_rad_per_count_x, st.calib_rad_per_count_y,
            g_cp_hooks && g_cp_hooks->look_hooked() ? 1 : 0,
            g_cp_hooks && g_cp_hooks->camera_hooked() ? 1 : 0,
            g_cp_hooks && g_cp_hooks->planes_hooked() ? 1 : 0];
    }

    // Periodic 5-second console telemetry (matches chasmlol's 5s log cadence)
    static uint64_t s_last_log_us = 0;
    uint64_t now = now_us();
    if (now - s_last_log_us >= 5000000ULL) {
        s_last_log_us = now;
        fprintf(stderr,
                "[FrameWarp] status: %s | base=%.0f shown=%.0f fps | presents=%llu fi=%llu warped=%llu | "
                "gpu=%.2fms gate=%.0fus | turning=%d calib=(%.5f,%.5f) | extra=%d freeze=%d black=%d\n",
                on ? "ON" : "OFF",
                g_telemetry->base_fps.load(), g_telemetry->shown_fps.load(),
                (unsigned long long)st.presents_seen, (unsigned long long)st.fi_calls_seen,
                (unsigned long long)g_telemetry->frames_warped.load(),
                g_telemetry->gpu_warp_ms.load(), g_telemetry->late_latch_avg_us.load(),
                st.mouse_is_turning ? 1 : 0,
                st.calib_rad_per_count_x, st.calib_rad_per_count_y,
                g_cfg->extra_fps.load(), g_cfg->freeze_frame.load() ? 1 : 0,
                g_cfg->debug_black_holes.load() ? 1 : 0);
    }
}
@end

static FrameWarpHudController* g_hud_ctrl = nil;

__attribute__((constructor))
static void metal_framewarp_dylib_init() {
    if (getenv("FRAMEWARP_DISABLE")) return;

    fprintf(stderr, "[FrameWarp] === macOS Reflex 2 Frame Warp (libMetalFrameWarp.dylib) Loading ===\n");

    g_cfg       = new Config();
    g_telemetry = new Telemetry();
    g_input     = new RawInputCapture();
    g_cp_hooks  = new CyberpunkARM64Hooks();

    bool hid_ok = g_input->start();
    fprintf(stderr, "[FrameWarp] Raw HID mouse capture: %s\n",
            hid_ok ? "ACTIVE" : "unavailable (grant Input Monitoring in System Settings -> Privacy & Security)");

    // Optional env overrides for deterministic CLI test bundles
    if (const char* v = getenv("FRAMEWARP_EXTRA_FPS"))   g_cfg->extra_fps.store(atoi(v));
    if (const char* v = getenv("FRAMEWARP_EDGE_BLUR"))   g_cfg->edge_blur.store(float(atof(v)));
    if (const char* v = getenv("FRAMEWARP_AHEAD"))       g_cfg->draw_ahead.store(float(atof(v)));
    if (const char* v = getenv("FRAMEWARP_INPUT_DELAY")) g_cfg->input_delay_ms.store(atoi(v));
    if (const char* v = getenv("FRAMEWARP_HUD_PRESERVE"))g_cfg->hud_preserve.store(atoi(v) != 0);
    if (const char* v = getenv("FRAMEWARP_LOW_LATENCY")) g_cfg->low_latency_queue.store(atoi(v) != 0);
    if (const char* v = getenv("FRAMEWARP_FG_WARP"))     g_cfg->fg_warp_enabled.store(atoi(v) != 0);
    if (const char* v = getenv("FRAMEWARP_BLACK_DEBUG")) g_cfg->debug_black_holes.store(atoi(v) != 0);
    if (const char* v = getenv("FRAMEWARP_MATCH_ACCEL")) {
        bool m = (atoi(v) != 0);
        g_cfg->match_macos_accel.store(m);
        g_input->set_prefer_accel(m);
    }

    // Install Phase 4 ARM64 hooks (fail-closed if cp2077_arm64_offsets.json missing or UUID mismatch)
    g_cp_hooks->init(g_cfg, g_input, getenv("FRAMEWARP_OFFSETS_JSON"));

    // Install Phase 2/3 MetalFX + Present hooks
    install_metal_hooks(g_cfg, g_telemetry, g_input, g_cp_hooks);

    // Register hotkey & timer handler once AppKit main queue is alive (creates ZERO NSWindows!)
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 1500LL * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        g_hud_ctrl = [[FrameWarpHudController alloc] init];
        [g_hud_ctrl setupUI];
    });

    // Lightweight 25ms command-file watcher (/tmp/fw_cmd) for standardized automated testing (`fw_autotest`).
    // Uses QOS_CLASS_USER_INTERACTIVE so macOS never coalesces 4ms synthetic ticks into 20ms bursts under AI load!
    static dispatch_queue_attr_t s_sweep_attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, -15);
    static dispatch_queue_t  s_sweep_q   = dispatch_queue_create("com.framewarp.autotest", s_sweep_attr);
    static dispatch_source_t s_cmd_timer = nil;
    s_cmd_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                         dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_LOW, 0));
    dispatch_source_set_timer(s_cmd_timer, dispatch_time(DISPATCH_TIME_NOW, 200LL * NSEC_PER_MSEC),
                              25ULL * NSEC_PER_MSEC, 5ULL * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(s_cmd_timer, ^{
        struct stat st{};
        if (stat("/tmp/fw_cmd", &st) != 0) return;
        FILE* f = fopen("/tmp/fw_cmd", "r");
        if (!f) return;
        char buf[4096] = {};
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        unlink("/tmp/fw_cmd");
        if (n == 0) return;

        struct SweepOp {
            bool        is_pause = false;
            int32_t     dx = 0, dy = 0;
            int         dur_ms = 0;
            int         snap_ms = -1;
            std::string snap_label;
        };
        std::vector<SweepOp> batch;

        char* saveptr = nullptr;
        for (char* line = strtok_r(buf, "\r\n", &saveptr); line; line = strtok_r(nullptr, "\r\n", &saveptr)) {
            char verb[64] = {}, a1[256] = {}, a2[64] = {}, a3[64] = {}, a4[64] = {}, a5[256] = {};
            int got = sscanf(line, "%63s %255s %63s %63s %63s %255s", verb, a1, a2, a3, a4, a5);
            if (got < 1) continue;
            if (strcmp(verb, "ping") == 0) {
                if (FILE* pf = fopen("/tmp/fw_pong.tmp", "w")) {
                    fprintf(pf, "v2_sweep look=%d cam=%d hidden=%d\n",
                            (g_cp_hooks && g_cp_hooks->look_hooked()) ? 1 : 0,
                            (g_cp_hooks && g_cp_hooks->camera_hooked()) ? 1 : 0,
                            is_cursor_hidden() ? 1 : 0);
                    fclose(pf);
                    rename("/tmp/fw_pong.tmp", "/tmp/fw_pong.txt");
                }
            } else if (strcmp(verb, "snap") == 0) {
                trigger_frame_burst(got >= 2 ? a1 : nullptr);
            } else if (strcmp(verb, "warp") == 0 && got >= 2 && g_cfg) {
                g_cfg->enabled.store(atoi(a1) != 0, std::memory_order_relaxed);
                fprintf(stderr, "[FrameWarp] Cmd: warp -> %d\n", atoi(a1) != 0);
            } else if (strcmp(verb, "ahead") == 0 && got >= 2 && g_cfg) {
                float v = std::clamp(float(atof(a1)), 0.0f, 2.0f);
                g_cfg->draw_ahead.store(v, std::memory_order_relaxed);
                fprintf(stderr, "[FrameWarp] Cmd: draw_ahead -> %.2f\n", v);
            } else if (strcmp(verb, "delay") == 0 && got >= 2 && g_cfg) {
                int v = std::clamp(atoi(a1), 0, 50);
                g_cfg->input_delay_ms.store(v, std::memory_order_relaxed);
                fprintf(stderr, "[FrameWarp] Cmd: input_delay_ms -> %d\n", v);
            } else if (strcmp(verb, "hud") == 0 && got >= 2 && g_cfg) {
                g_cfg->hud_preserve.store(atoi(a1) != 0, std::memory_order_relaxed);
                fprintf(stderr, "[FrameWarp] Cmd: hud_preserve -> %d\n", atoi(a1) != 0);
            } else if (strcmp(verb, "auto_burst") == 0 && got >= 2) {
                set_auto_burst_enabled(atoi(a1) != 0);
            } else if (strcmp(verb, "sweep") == 0 && got >= 4) {
                SweepOp op{};
                op.dx      = atoi(a1);
                op.dy      = atoi(a2);
                op.dur_ms  = std::clamp(atoi(a3), 4, 5000);
                op.snap_ms = (got >= 5) ? atoi(a4) : -1;
                if (got >= 6 && strcmp(a5, "-") != 0) op.snap_label = a5;
                batch.push_back(std::move(op));
            } else if (strcmp(verb, "pause") == 0 && got >= 2) {
                SweepOp op{};
                op.is_pause = true;
                op.dur_ms   = std::clamp(atoi(a1), 1, 5000);
                batch.push_back(std::move(op));
            }
        }

        if (!batch.empty()) {
            dispatch_async(s_sweep_q, ^{
                mach_timebase_info_data_t tb{};
                mach_timebase_info(&tb);
                auto us_to_mach = [&](uint64_t us) { return (us * 1000ULL * tb.denom) / tb.numer; };
                constexpr int kTickMs = 4; // 250 Hz exact pacing
                uint64_t tick_mach = us_to_mach(uint64_t(kTickMs) * 1000ULL);

                for (const auto& op : batch) {
                    if (op.is_pause) {
                        mach_wait_until(mach_absolute_time() + us_to_mach(uint64_t(op.dur_ms) * 1000ULL));
                        continue;
                    }
                    int ticks = std::max(1, op.dur_ms / kTickMs);
                    double sx = double(op.dx) / double(ticks);
                    double sy = double(op.dy) / double(ticks);
                    double ax = 0.0, ay = 0.0;
                    int32_t sent_x = 0, sent_y = 0;
                    bool snapped = false;
                    uint64_t next_t = mach_absolute_time();

                    for (int i = 0; i < ticks; ++i) {
                        if (op.snap_ms >= 0 && !snapped && (i * kTickMs) >= op.snap_ms) {
                            unlink("/tmp/fw_last_burst.txt");
                            trigger_frame_burst(op.snap_label.empty() ? nullptr : op.snap_label.c_str());
                            snapped = true;
                        }
                        ax += sx;
                        ay += sy;
                        int32_t dx = (i == ticks - 1) ? (op.dx - sent_x) : int32_t(std::lround(ax) - sent_x);
                        int32_t dy = (i == ticks - 1) ? (op.dy - sent_y) : int32_t(std::lround(ay) - sent_y);
                        sent_x += dx;
                        sent_y += dy;
                        if (dx != 0 || dy != 0) {
                            if (g_input)    g_input->inject_accel_delta(double(dx), double(dy), now_us());
                            if (g_cp_hooks) g_cp_hooks->inject_synthetic_look(double(dx), double(dy));
                        }
                        next_t += tick_mach;
                        mach_wait_until(next_t);
                    }
                }
                if (FILE* df = fopen("/tmp/fw_sweep_done.tmp", "w")) {
                    fprintf(df, "ok\n");
                    fclose(df);
                    rename("/tmp/fw_sweep_done.tmp", "/tmp/fw_sweep_done.txt");
                }
            });
        }
    });
    dispatch_resume(s_cmd_timer);
}
