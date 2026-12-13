// Injectable Entry Point (`libMetalFrameWarp.dylib`) for Cyberpunk 2077 (and MetalFX macOS games).
// Installs:
//   1. Real-time IOHIDManager mouse + GameController capture
//   2. MetalFX + MTLCommandBuffer + CAMetalLayer Frame Warp hooks
//   3. Phase 4 Cyberpunk 2077 ARM64 native Draw Ahead / Look Code hooks (fail-closed by Mach-O UUID)
//   4. Sleek floating native macOS HUD settings panel (F9) & compact live FPS/latency OSD + F10 toggle

#import <Cocoa/Cocoa.h>
#import <Foundation/Foundation.h>
#import <IOKit/hid/IOHIDUsageTables.h>
#import <CoreGraphics/CGWindowLevel.h>

#include "core/config.h"
#include "core/input_hid.h"
#include "dylib/cp2077_arm64.h"
#include "dylib/metal_hooks.h"

#include <cstdio>
#include <cstdlib>

using namespace fw;

static Config*              g_cfg       = nullptr;
static Telemetry*           g_telemetry = nullptr;
static RawInputCapture*     g_input     = nullptr;
static CyberpunkARM64Hooks* g_cp_hooks  = nullptr;

@interface FrameWarpHudController : NSObject
@property (nonatomic, strong) NSPanel*     osdWindow;
@property (nonatomic, strong) NSTextField* osdLabel;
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
    __weak NSWindow* _attachedGameWin;
    BOOL _menuUnlockedCursor;
}

- (NSWindow*)findGameWindow {
    NSWindow* best = nil;
    CGFloat bestArea = 0;
    for (NSWindow* w in [NSApp windows]) {
        if (w == _osdWindow || w == _menuWindow) continue;
        if (!w.isVisible || [w isKindOfClass:[NSPanel class]]) continue;
        CGFloat area = w.frame.size.width * w.frame.size.height;
        if (area > bestArea) {
            bestArea = area;
            best = w;
        }
    }
    return best;
}

- (void)attachPanel:(NSPanel*)panel toGameWindow:(NSWindow*)gw {
    if (!panel || !gw) return;
    if (panel.parentWindow != gw) {
        if (panel.parentWindow) [panel.parentWindow removeChildWindow:panel];
        [gw addChildWindow:panel ordered:NSWindowAbove];
    }
}

- (void)syncOverlayAttachment {
    if (![NSApp isActive]) return;
    NSWindow* gw = [self findGameWindow];
    if (!gw) return;
    _attachedGameWin = gw;

    // Position OSD neatly at top-left of the actual game window (never stranded on Space 1!)
    NSRect gf = gw.frame;
    NSRect osdF = NSMakeRect(gf.origin.x + 20, gf.origin.y + gf.size.height - 76, 410, 52);
    if (!NSEqualRects(_osdWindow.frame, osdF)) {
        [_osdWindow setFrame:osdF display:NO];
    }
    [self attachPanel:_osdWindow toGameWindow:gw];
    if (!_osdWindow.isVisible) {
        [_osdWindow orderFront:nil];
    }
    if (_menuWindow.isVisible) {
        [self attachPanel:_menuWindow toGameWindow:gw];
    }
}

- (void)setMenuVisible:(BOOL)show {
    if (show) {
        NSWindow* gw = [self findGameWindow];
        if (gw) {
            NSRect gf = gw.frame;
            NSRect mf = _menuWindow.frame;
            mf.origin.x = gf.origin.x + 40;
            mf.origin.y = gf.origin.y + std::max<CGFloat>(60.0, gf.size.height - mf.size.height - 96);
            [_menuWindow setFrame:mf display:NO];
            [self attachPanel:_menuWindow toGameWindow:gw];
        }
        [_menuWindow orderFront:nil];
        // Explicitly release Cyberpunk's raw mouse lock & show cursor so sliders/checkboxes are always clickable!
        CGAssociateMouseAndMouseCursorPosition(true);
        CGDisplayShowCursor(kCGDirectMainDisplay);
        [NSCursor unhide];
        _menuUnlockedCursor = YES;
        fprintf(stderr, "[FrameWarp] Hotkey: Menu shown (cursor unlocked)\n");
    } else {
        if (_menuWindow.parentWindow) [_menuWindow.parentWindow removeChildWindow:_menuWindow];
        [_menuWindow orderOut:nil];
        if (_menuUnlockedCursor) {
            _menuUnlockedCursor = NO;
            // Re-lock mouse only if Cyberpunk is active (gameplay resumes immediately)
            if ([NSApp isActive]) {
                CGAssociateMouseAndMouseCursorPosition(true);
            }
        }
        fprintf(stderr, "[FrameWarp] Hotkey: Menu hidden\n");
    }
}

- (void)onAppResignActive:(NSNotification*)note {
    (void)note;
    if (_osdWindow.parentWindow) [_osdWindow.parentWindow removeChildWindow:_osdWindow];
    if (_menuWindow.parentWindow) [_menuWindow.parentWindow removeChildWindow:_menuWindow];
    [_osdWindow orderOut:nil];
    [_menuWindow orderOut:nil];
    _attachedGameWin = nil;
}

- (void)onAppBecomeActive:(NSNotification*)note {
    (void)note;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 150LL * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        [self syncOverlayAttachment];
    });
}

- (void)setupUI {
    // 1. Compact Top-Left Live Latency/FPS OSD (click-through child of Cyberpunk's window — zero Space bounce!)
    NSRect osdRect = NSMakeRect(20, 900, 410, 52);
    _osdWindow = [[NSPanel alloc] initWithContentRect:osdRect
                                            styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
                                              backing:NSBackingStoreBuffered
                                                defer:NO];
    _osdWindow.opaque = NO;
    _osdWindow.backgroundColor = [NSColor colorWithRed:0.04 green:0.05 blue:0.09 alpha:0.80];
    _osdWindow.ignoresMouseEvents = YES;
    _osdWindow.hidesOnDeactivate = YES;
    _osdWindow.level = NSFloatingWindowLevel;
    _osdWindow.collectionBehavior = NSWindowCollectionBehaviorFullScreenAuxiliary |
                                    NSWindowCollectionBehaviorTransient;

    _osdLabel = [NSTextField labelWithString:@"macOS Frame Warp | Ctrl+Opt+M Menu | Ctrl+Opt+W Toggle"];
    _osdLabel.frame = NSMakeRect(10, 6, 390, 40);
    _osdLabel.font = [NSFont monospacedSystemFontOfSize:11.5 weight:NSFontWeightMedium];
    _osdLabel.textColor = [NSColor colorWithRed:0.15 green:0.95 blue:0.95 alpha:1.0];
    _osdLabel.maximumNumberOfLines = 2;
    [_osdWindow.contentView addSubview:_osdLabel];

    // 2. Full Settings Menu Panel (toggled via Ctrl+Option+M or F9)
    //    Attached as a child window of Cyberpunk's main window at NSFloatingWindowLevel so Cmd+Tab & Dock
    //    Space switching work 100% natively without bouncing back to Desktop Space 1!
    NSRect mRect = NSMakeRect(40, 220, 410, 532);
    _menuWindow = [[NSPanel alloc] initWithContentRect:mRect
                                             styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                        NSWindowStyleMaskUtilityWindow | NSWindowStyleMaskHUDWindow |
                                                        NSWindowStyleMaskNonactivatingPanel)
                                               backing:NSBackingStoreBuffered
                                                 defer:NO];
    _menuWindow.title = @"macOS Reflex 2 Frame Warp (Ctrl+Opt+M Menu / Ctrl+Opt+W Toggle)";
    _menuWindow.hidesOnDeactivate = YES;
    _menuWindow.floatingPanel = YES;
    _menuWindow.level = NSFloatingWindowLevel;
    _menuWindow.collectionBehavior = NSWindowCollectionBehaviorFullScreenAuxiliary |
                                     NSWindowCollectionBehaviorTransient;

    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(onAppResignActive:)
                                                 name:NSApplicationDidResignActiveNotification
                                               object:nil];
    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(onAppBecomeActive:)
                                                 name:NSApplicationDidBecomeActiveNotification
                                               object:nil];

    NSView* cv = _menuWindow.contentView;
    CGFloat y = 482;

    auto addCheck = [&](NSString* title, BOOL initial, SEL action) -> NSButton* {
        NSButton* b = [NSButton checkboxWithTitle:title target:self action:action];
        b.frame = NSMakeRect(16, y, 358, 22);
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

    _chkEnabled     = addCheck(@"Enable Frame Warp (Ctrl+Opt+W / F10)", g_cfg->enabled.load(), @selector(onControlsChanged:));
    _chkFG          = addCheck(@"Warp MetalFX Frame Interpolation (2x FG)", g_cfg->fg_warp_enabled.load(), @selector(onControlsChanged:));
    _chkHudPreserve = addCheck(@"Pin HUD (SDR Only — HDR tonemap differs)", g_cfg->hud_preserve.load(), @selector(onControlsChanged:));
    _chkLowLatQueue = addCheck(@"Low-Latency Swapchain (2 Drawables)", g_cfg->low_latency_queue.load(), @selector(onControlsChanged:));
    _chkMatchAccel  = addCheck(@"Match macOS Mouse Accel (CGEventTap)", g_cfg->match_macos_accel.load(), @selector(onControlsChanged:));
    _chkLateLatch   = addCheck(@"Apple Silicon UMA Late-Latching Gate", g_cfg->late_latch_enabled.load(), @selector(onControlsChanged:));
    _chkFreeze    = addCheck(@"Advanced: Freeze Frame (Look Around)", g_cfg->freeze_frame.load(), @selector(onControlsChanged:));
    _chkBlack     = addCheck(@"Advanced: Black Disocclusion Debug", g_cfg->debug_black_holes.load(), @selector(onControlsChanged:));

    y -= 6;
    _sldExtra = addSlider(@"Extra Frames FPS", 0, 240, g_cfg->extra_fps.load(), @selector(onControlsChanged:), &_valExtra);
    _sldAhead = addSlider(@"Draw Ahead (PgUp/Dn)", 0.0, 2.0, g_cfg->draw_ahead.load(), @selector(onControlsChanged:), &_valAhead);
    _sldDelay = addSlider(@"Input Delay (ms)", 0, 50, g_cfg->input_delay_ms.load(), @selector(onControlsChanged:), &_valDelay);
    _sldBlur  = addSlider(@"Edge Blur", 0.0, 2.0, g_cfg->edge_blur.load(), @selector(onControlsChanged:), &_valBlur);
    _sldVm    = addSlider(@"Viewmodel Mask (m)", 0.0, 1.5, g_cfg->viewmodel_metres.load(), @selector(onControlsChanged:), &_valVm);
    _sldZoom  = addSlider(@"Zoom Out (deg)", 0.0, 70.0, g_cfg->zoom_out_deg.load(), @selector(onControlsChanged:), &_valZoom);
    _sldSens  = addSlider(@"Mouse Sens Scale", 0.1, 4.0, get_manual_sensitivity_scale(), @selector(onControlsChanged:), &_valSens);

    _statusLabel = [NSTextField labelWithString:@"Path: waiting..."];
    _statusLabel.frame = NSMakeRect(16, 12, 358, 56);
    _statusLabel.font = [NSFont monospacedSystemFontOfSize:10.5 weight:NSFontWeightRegular];
    _statusLabel.maximumNumberOfLines = 3;
    [cv addSubview:_statusLabel];

    // 3. Raw IOHIDManager keyboard hotkeys (works even when Cyberpunk grabs raw input in fullscreen!)
    //    Ctrl+Opt+W (or F10) : Toggle Frame Warp ON/OFF
    //    Ctrl+Opt+M (or F9)  : Toggle Settings Menu Panel
    //    Ctrl+Opt+E          : Cycle Extra Frames (0 / 120 / 240)
    //    Ctrl+Opt+F          : Toggle Freeze Frame (look around inside 1 frozen frame!)
    //    Ctrl+Opt+B          : Toggle Black Disocclusion Debug
    //    Ctrl+Opt+[ / ]      : Zoom Out (-10 / +10 deg)
    //    Ctrl+Opt+Up / Down  : Draw Ahead (+/- 0.10)
    __weak FrameWarpHudController* weakSelf = self;
    if (g_input) {
        g_input->set_hotkey_callback([weakSelf](const HotkeyEvent& ev) {
            bool combo = ev.ctrl && ev.opt;
            uint32_t u = ev.hid_usage;
            bool handled = (u == kHIDUsage_KeyboardF10 || u == kHIDUsage_KeyboardF9 ||
                            (combo && (u == kHIDUsage_KeyboardW || u == kHIDUsage_KeyboardM ||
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
                    s->_chkEnabled.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Frame Warp -> %s\n", v ? "ON" : "OFF");
                } else if (u == kHIDUsage_KeyboardF9 || (combo && u == kHIDUsage_KeyboardM)) {
                    [s setMenuVisible:!s.menuWindow.isVisible];
                } else if (combo && u == kHIDUsage_KeyboardE) {
                    int cur = g_cfg->extra_fps.load();
                    int nxt = (cur == 0) ? 120 : (cur == 120) ? 240 : 0;
                    g_cfg->extra_fps.store(nxt);
                    s->_sldExtra.doubleValue = nxt;
                    s->_valExtra.stringValue = nxt > 0 ? [NSString stringWithFormat:@"%d", nxt] : @"OFF";
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Extra Frames -> %d\n", nxt);
                } else if (combo && u == kHIDUsage_KeyboardF) {
                    bool v = !g_cfg->freeze_frame.load();
                    g_cfg->freeze_frame.store(v);
                    s->_chkFreeze.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Freeze Frame -> %s\n", v ? "ON" : "OFF");
                } else if (combo && u == kHIDUsage_KeyboardH) {
                    bool v = !g_cfg->hud_preserve.load();
                    g_cfg->hud_preserve.store(v);
                    s->_chkHudPreserve.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: HUD Isolation -> %s\n", v ? "ON" : "OFF");
                } else if (combo && u == kHIDUsage_KeyboardB) {
                    bool v = !g_cfg->debug_black_holes.load();
                    g_cfg->debug_black_holes.store(v);
                    s->_chkBlack.state = v ? NSControlStateValueOn : NSControlStateValueOff;
                    NSBeep();
                    fprintf(stderr, "[FrameWarp] Hotkey: Black Disocclusions -> %s\n", v ? "ON" : "OFF");
                } else if (combo && u == kHIDUsage_KeyboardOpenBracket) {
                    float v = std::max(0.0f, g_cfg->zoom_out_deg.load() - 10.0f);
                    g_cfg->zoom_out_deg.store(v);
                    s->_sldZoom.doubleValue = v;
                    s->_valZoom.stringValue = [NSString stringWithFormat:@"%.0f°", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Zoom Out -> %.0f deg\n", v);
                } else if (combo && u == kHIDUsage_KeyboardCloseBracket) {
                    float v = std::min(70.0f, g_cfg->zoom_out_deg.load() + 10.0f);
                    g_cfg->zoom_out_deg.store(v);
                    s->_sldZoom.doubleValue = v;
                    s->_valZoom.stringValue = [NSString stringWithFormat:@"%.0f°", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Zoom Out -> %.0f deg\n", v);
                } else if (combo && u == kHIDUsage_KeyboardUpArrow) {
                    float v = std::min(2.0f, g_cfg->draw_ahead.load() + 0.10f);
                    g_cfg->draw_ahead.store(v);
                    s->_sldAhead.doubleValue = v;
                    s->_valAhead.stringValue = [NSString stringWithFormat:@"%.2f", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Draw Ahead -> %.2f\n", v);
                } else if (combo && u == kHIDUsage_KeyboardDownArrow) {
                    float v = std::max(0.0f, g_cfg->draw_ahead.load() - 0.10f);
                    g_cfg->draw_ahead.store(v);
                    s->_sldAhead.doubleValue = v;
                    s->_valAhead.stringValue = [NSString stringWithFormat:@"%.2f", v];
                    fprintf(stderr, "[FrameWarp] Hotkey: Draw Ahead -> %.2f\n", v);
                }
            });
        });
    }

    // 4. Periodic 4Hz OSD refresh + child-window attachment sync
    _updateTimer = [NSTimer scheduledTimerWithTimeInterval:0.25
                                                    target:self
                                                  selector:@selector(refreshTelemetry:)
                                                  userInfo:nil
                                                   repeats:YES];
    [self syncOverlayAttachment];
}

- (void)onControlsChanged:(id)sender {
    (void)sender;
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
    [self syncOverlayAttachment];
    HookRuntimeStatus st = get_hook_runtime_status();
    bool on = g_cfg->enabled.load();

    _osdLabel.stringValue = [NSString stringWithFormat:
        @"Frame Warp: %s | Base %.0f / Shown %.0f FPS | GPU %.2fms\n"
        @"Lat: %.1fms -> %.1fms | Gate %.0fus | Ctrl+Opt+M/W",
        on ? "ON " : "OFF",
        g_telemetry->base_fps.load(),
        g_telemetry->shown_fps.load(),
        g_telemetry->gpu_warp_ms.load(),
        g_telemetry->game_latency_ms.load(),
        on ? g_telemetry->warp_latency_ms.load() : g_telemetry->game_latency_ms.load(),
        g_telemetry->late_latch_avg_us.load()];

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

    // Setup floating HUD & hotkeys once AppKit main queue is alive
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 1500LL * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        g_hud_ctrl = [[FrameWarpHudController alloc] init];
        [g_hud_ctrl setupUI];
    });
}
