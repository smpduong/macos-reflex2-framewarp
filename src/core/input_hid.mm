#import "core/input_hid.h"
#import "core/config.h"

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <IOKit/hid/IOHIDManager.h>
#import <IOKit/hid/IOHIDUsageTables.h>
#import <GameController/GameController.h>
#import <pthread.h>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <thread>

namespace fw {

struct RawInputCapture::Impl {
    std::thread         hid_thread;
    CFRunLoopRef        run_loop    = nullptr;
    IOHIDManagerRef     hid_mgr     = nullptr;
    CFMachPortRef       event_tap   = nullptr;
    CFRunLoopSourceRef  tap_source  = nullptr;
    std::atomic<float>  stick_rx{0.0f};
    std::atomic<float>  stick_ry{0.0f};
    std::atomic<uint64_t> stick_us{0};
    std::atomic<bool>   stick_connected{false};
    id                  gc_connect_obs    = nil;
    id                  gc_disconnect_obs = nil;

    // Keyboard modifier tracking for raw IOHIDManager hotkeys
    bool                mod_ctrl  = false;
    bool                mod_opt   = false;
    bool                mod_shift = false;
    bool                mod_cmd   = false;
    std::mutex          hk_mtx;
    HotkeyCallback      hk_cb;
};

static void hid_value_callback(void* context, IOReturn /*result*/, void* /*sender*/, IOHIDValueRef value) {
    auto* cap = static_cast<RawInputCapture*>(context);
    IOHIDElementRef elem = IOHIDValueGetElement(value);
    if (!elem) return;

    uint32_t page  = IOHIDElementGetUsagePage(elem);
    uint32_t usage = IOHIDElementGetUsage(elem);
    CFIndex  iv    = IOHIDValueGetIntegerValue(value);

    if (page == kHIDPage_GenericDesktop) {
        if (usage == kHIDUsage_GD_X && iv != 0) {
            cap->inject_mouse_delta(static_cast<int32_t>(iv), 0);
        } else if (usage == kHIDUsage_GD_Y && iv != 0) {
            cap->inject_mouse_delta(0, static_cast<int32_t>(iv));
        }
    } else if (page == kHIDPage_KeyboardOrKeypad) {
        cap->handle_hid_key(usage, iv != 0);
    }
}

static CGEventRef cg_mouse_tap_callback(CGEventTapProxy /*proxy*/, CGEventType type, CGEventRef event, void* userInfo) {
    auto* cap = static_cast<RawInputCapture*>(userInfo);
    if (!cap) return event;
    if (type == kCGEventTapDisabledByTimeout || type == kCGEventTapDisabledByUserInput) {
        cap->reenable_event_tap();
        return event;
    }
    double dx = CGEventGetDoubleValueField(event, kCGMouseEventDeltaX);
    double dy = CGEventGetDoubleValueField(event, kCGMouseEventDeltaY);
    if (dx != 0.0 || dy != 0.0) {
        cap->inject_accel_delta(dx, dy);
    }
    return event;
}

void RawInputCapture::reenable_event_tap() {
    if (impl_ && impl_->event_tap) {
        CGEventTapEnable(impl_->event_tap, true);
    }
}

RawInputCapture::RawInputCapture() : impl_(new Impl()) {
    ring_[0] = {};
    accel_ring_[0] = {};
}

RawInputCapture::~RawInputCapture() {
    stop();
    delete impl_;
    impl_ = nullptr;
}

bool RawInputCapture::start() {
    if (running_.exchange(true)) return true;

    // 1. Setup GameController observer for right-stick tracking
    auto attach_controller = ^(GCController* controller) {
        if (!controller.extendedGamepad) return;
        impl_->stick_connected.store(true, std::memory_order_relaxed);
        controller.extendedGamepad.rightThumbstick.valueChangedHandler =
            ^(GCControllerDirectionPad* /*dpad*/, float xValue, float yValue) {
                impl_->stick_rx.store(xValue, std::memory_order_relaxed);
                impl_->stick_ry.store(yValue, std::memory_order_relaxed);
                impl_->stick_us.store(now_us(), std::memory_order_relaxed);
            };
    };

    for (GCController* c in [GCController controllers]) {
        attach_controller(c);
    }
    impl_->gc_connect_obs = [[NSNotificationCenter defaultCenter]
        addObserverForName:GCControllerDidConnectNotification
                    object:nil
                     queue:nil
                usingBlock:^(NSNotification* note) {
                    attach_controller((GCController*)note.object);
                }];
    impl_->gc_disconnect_obs = [[NSNotificationCenter defaultCenter]
        addObserverForName:GCControllerDidDisconnectNotification
                    object:nil
                     queue:nil
                usingBlock:^(NSNotification* /*note*/) {
                    if ([GCController controllers].count == 0) {
                        impl_->stick_connected.store(false, std::memory_order_relaxed);
                        impl_->stick_rx.store(0.0f, std::memory_order_relaxed);
                        impl_->stick_ry.store(0.0f, std::memory_order_relaxed);
                    }
                }];

    // 2. Start high-priority IOHIDManager thread for raw 1000Hz–8000Hz mouse reports
    std::atomic<bool> init_done{false};
    impl_->hid_thread = std::thread([this, &init_done]() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        pthread_setname_np("FrameWarp.HID");

        IOHIDManagerRef mgr = IOHIDManagerCreate(kCFAllocatorDefault, kIOHIDOptionsTypeNone);
        if (!mgr) {
            init_done.store(true, std::memory_order_release);
            return;
        }

        // Match both HID mice and HID keyboards (so hotkeys work even inside raw-input fullscreen games!)
        NSArray* matches = @[
            @{
                @(kIOHIDDeviceUsagePageKey): @(kHIDPage_GenericDesktop),
                @(kIOHIDDeviceUsageKey):     @(kHIDUsage_GD_Mouse)
            },
            @{
                @(kIOHIDDeviceUsagePageKey): @(kHIDPage_GenericDesktop),
                @(kIOHIDDeviceUsageKey):     @(kHIDUsage_GD_Keyboard)
            }
        ];
        IOHIDManagerSetDeviceMatchingMultiple(mgr, (__bridge CFArrayRef)matches);
        IOHIDManagerRegisterInputValueCallback(mgr, hid_value_callback, this);

        CFRunLoopRef rl = CFRunLoopGetCurrent();
        impl_->run_loop = rl;
        impl_->hid_mgr  = mgr;
        IOHIDManagerScheduleWithRunLoop(mgr, rl, kCFRunLoopDefaultMode);

        // Also install a listen-only 1000Hz CGEventTap on this same real-time thread so we receive
        // macOS WindowServer's exact accelerated deltas (matching Cyberpunk's NSEvent.deltaX/deltaY!).
        CGEventMask mask = CGEventMaskBit(kCGEventMouseMoved) |
                           CGEventMaskBit(kCGEventLeftMouseDragged) |
                           CGEventMaskBit(kCGEventRightMouseDragged) |
                           CGEventMaskBit(kCGEventOtherMouseDragged);
        CFMachPortRef tap = CGEventTapCreate(kCGHIDEventTap, kCGHeadInsertEventTap,
                                             kCGEventTapOptionListenOnly, mask,
                                             cg_mouse_tap_callback, this);
        if (!tap) {
            tap = CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap,
                                   kCGEventTapOptionListenOnly, mask,
                                   cg_mouse_tap_callback, this);
        }
        if (tap) {
            CFRunLoopSourceRef src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0);
            CFRunLoopAddSource(rl, src, kCFRunLoopCommonModes);
            CGEventTapEnable(tap, true);
            impl_->event_tap  = tap;
            impl_->tap_source = src;
            accel_active_.store(true, std::memory_order_release);
        }

        IOReturn rc = IOHIDManagerOpen(mgr, kIOHIDOptionsTypeNone);
        if (rc == kIOReturnSuccess || tap != nullptr) {
            hid_active_.store(rc == kIOReturnSuccess, std::memory_order_release);
            init_done.store(true, std::memory_order_release);
            CFRunLoopRun();
            if (rc == kIOReturnSuccess) IOHIDManagerClose(mgr, kIOHIDOptionsTypeNone);
        } else {
            // Usually means Input Monitoring permission has not been granted yet.
            hid_active_.store(false, std::memory_order_release);
            init_done.store(true, std::memory_order_release);
        }

        if (impl_->tap_source) {
            CFRunLoopRemoveSource(rl, impl_->tap_source, kCFRunLoopCommonModes);
            CFRelease(impl_->tap_source);
            impl_->tap_source = nullptr;
        }
        if (impl_->event_tap) {
            CGEventTapEnable(impl_->event_tap, false);
            CFRelease(impl_->event_tap);
            impl_->event_tap = nullptr;
        }
        accel_active_.store(false, std::memory_order_relaxed);
        IOHIDManagerUnscheduleFromRunLoop(mgr, rl, kCFRunLoopDefaultMode);
        CFRelease(mgr);
        impl_->hid_mgr  = nullptr;
        impl_->run_loop = nullptr;
    });

    // Wait briefly (up to 250ms) for HID open result
    uint64_t deadline = now_us() + 250000;
    while (!init_done.load(std::memory_order_acquire) && now_us() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    return hid_active_.load(std::memory_order_acquire);
}

void RawInputCapture::stop() {
    if (!running_.exchange(false)) return;

    if (impl_->run_loop) {
        CFRunLoopStop(impl_->run_loop);
    }
    if (impl_->hid_thread.joinable()) {
        impl_->hid_thread.join();
    }
    if (impl_->gc_connect_obs) {
        [[NSNotificationCenter defaultCenter] removeObserver:impl_->gc_connect_obs];
        impl_->gc_connect_obs = nil;
    }
    if (impl_->gc_disconnect_obs) {
        [[NSNotificationCenter defaultCenter] removeObserver:impl_->gc_disconnect_obs];
        impl_->gc_disconnect_obs = nil;
    }
    hid_active_.store(false, std::memory_order_relaxed);
}

void RawInputCapture::inject_mouse_delta(int32_t dx, int32_t dy, uint64_t timestamp_us) {
    if (dx == 0 && dy == 0) return;
    uint64_t prev_seq = count_.load(std::memory_order_relaxed);
    const MouseReport& prev = ring_[prev_seq % kRingSize];

    uint64_t next_seq = prev_seq + 1;
    MouseReport& dst  = ring_[next_seq % kRingSize];
    dst.dx     = dx;
    dst.dy     = dy;
    dst.sum_x  = prev.sum_x + dx;
    dst.sum_y  = prev.sum_y + dy;
    dst.sum_xf = double(dst.sum_x);
    dst.sum_yf = double(dst.sum_y);
    dst.us     = timestamp_us ? timestamp_us : now_us();

    count_.store(next_seq, std::memory_order_release);
}

void RawInputCapture::inject_accel_delta(double dx, double dy, uint64_t timestamp_us) {
    if (dx == 0.0 && dy == 0.0) return;
    accel_accum_x_ += dx;
    accel_accum_y_ += dy;
    int64_t sx = llround(accel_accum_x_);
    int64_t sy = llround(accel_accum_y_);

    uint64_t prev_seq = accel_count_.load(std::memory_order_relaxed);
    const MouseReport& prev = accel_ring_[prev_seq % kRingSize];
    int32_t idx = int32_t(sx - prev.sum_x);
    int32_t idy = int32_t(sy - prev.sum_y);

    // Record EVERY non-zero sub-pixel delta so sum_xf/sum_yf stays 100% continuous (no 0.13-deg stair-stepping!).
    uint64_t next_seq = prev_seq + 1;
    MouseReport& dst  = accel_ring_[next_seq % kRingSize];
    dst.dx     = idx;
    dst.dy     = idy;
    dst.sum_x  = sx;
    dst.sum_y  = sy;
    dst.sum_xf = accel_accum_x_;
    dst.sum_yf = accel_accum_y_;
    dst.us     = timestamp_us ? timestamp_us : now_us();

    // Sync raw IOHID anchor & instantaneous accel/raw scale so latest_mouse_f() can bridge
    // 1000Hz hardware HID packets across macOS WindowServer CGEventTap coalescing gaps!
    uint64_t rseq = count_.load(std::memory_order_acquire);
    if (rseq > 0) {
        const MouseReport& rr = ring_[rseq % kRingSize];
        int64_t prev_rx = last_accel_raw_x_.exchange(rr.sum_x, std::memory_order_relaxed);
        int64_t prev_ry = last_accel_raw_y_.exchange(rr.sum_y, std::memory_order_relaxed);
        int64_t drx = rr.sum_x - prev_rx;
        int64_t dry = rr.sum_y - prev_ry;
        if (std::abs(drx) >= 2 && std::fabs(dx) >= 1.0 && (dx * double(drx)) > 0.0) {
            double ratio = std::clamp(dx / double(drx), 0.5, 4.0);
            double cur = accel_per_raw_x_.load(std::memory_order_relaxed);
            accel_per_raw_x_.store(cur * 0.75 + ratio * 0.25, std::memory_order_relaxed);
        }
        if (std::abs(dry) >= 2 && std::fabs(dy) >= 1.0 && (dy * double(dry)) > 0.0) {
            double ratio = std::clamp(dy / double(dry), 0.5, 4.0);
            double cur = accel_per_raw_y_.load(std::memory_order_relaxed);
            accel_per_raw_y_.store(cur * 0.75 + ratio * 0.25, std::memory_order_relaxed);
        }
    }

    accel_count_.store(next_seq, std::memory_order_release);
}

bool RawInputCapture::using_accel_stream() const {
    return prefer_accel_.load(std::memory_order_relaxed) &&
           accel_count_.load(std::memory_order_acquire) > 0;
}

const char* RawInputCapture::mouse_source_name() const {
    if (using_accel_stream()) return "CGEvent(Accel)";
    if (hid_active_.load(std::memory_order_relaxed)) return "IOHID(Raw)";
    return "Injected";
}

uint64_t RawInputCapture::latest_mouse(int64_t& sum_x, int64_t& sum_y, uint64_t* out_us) const {
    bool use_acc = using_accel_stream();
    const MouseReport* rb = use_acc ? accel_ring_ : ring_;
    uint64_t seq = (use_acc ? accel_count_ : count_).load(std::memory_order_acquire);
    const MouseReport& r = rb[seq % kRingSize];
    sum_x = r.sum_x;
    sum_y = r.sum_y;
    if (out_us) *out_us = r.us;
    return seq;
}

uint64_t RawInputCapture::latest_mouse_f(double& sum_x, double& sum_y, uint64_t* out_us) const {
    bool use_acc = using_accel_stream();
    const MouseReport* rb = use_acc ? accel_ring_ : ring_;
    uint64_t seq = (use_acc ? accel_count_ : count_).load(std::memory_order_acquire);
    const MouseReport& r = rb[seq % kRingSize];
    sum_x = r.sum_xf;
    sum_y = r.sum_yf;
    uint64_t eff_us = r.us;

    // Bridge fresh 1000Hz IOHID hardware packets that arrived AFTER the last coalesced CGEventTap batch!
    // Eliminates the 11ms CGEventTap freeze frames observed in 90 FPS burst capture (POST_dx stalling to 0)!
    if (use_acc) {
        uint64_t rseq = count_.load(std::memory_order_acquire);
        if (rseq > 0) {
            const MouseReport& rr = ring_[rseq % kRingSize];
            if (rr.us > r.us && (rr.us - r.us) <= 25000ULL) {
                int64_t anchor_x = last_accel_raw_x_.load(std::memory_order_relaxed);
                int64_t anchor_y = last_accel_raw_y_.load(std::memory_order_relaxed);
                int64_t drx = rr.sum_x - anchor_x;
                int64_t dry = rr.sum_y - anchor_y;
                if (std::abs(drx) <= 200 && std::abs(dry) <= 200) {
                    sum_x += double(drx) * accel_per_raw_x_.load(std::memory_order_relaxed);
                    sum_y += double(dry) * accel_per_raw_y_.load(std::memory_order_relaxed);
                    eff_us = rr.us;
                }
            }
        }
    }
    if (out_us) *out_us = eff_us;
    return seq;
}

uint64_t RawInputCapture::latest_raw_mouse(int64_t& sum_x, int64_t& sum_y, uint64_t* out_us) const {
    uint64_t seq = count_.load(std::memory_order_acquire);
    const MouseReport& r = ring_[seq % kRingSize];
    sum_x = r.sum_x;
    sum_y = r.sum_y;
    if (out_us) *out_us = r.us;
    return seq;
}

bool RawInputCapture::mouse_at_seq(uint64_t seq, int64_t& sum_x, int64_t& sum_y, uint64_t* out_us) const {
    bool use_acc = using_accel_stream();
    const MouseReport* rb = use_acc ? accel_ring_ : ring_;
    uint64_t newest = (use_acc ? accel_count_ : count_).load(std::memory_order_acquire);
    if (newest == 0 || seq > newest) return false;
    if (newest > kRingSize - 2 && seq < newest - (kRingSize - 2)) return false;
    const MouseReport& r = rb[seq % kRingSize];
    sum_x = r.sum_x;
    sum_y = r.sum_y;
    if (out_us) *out_us = r.us;
    return true;
}

uint64_t RawInputCapture::mouse_at_time(uint64_t target_us, int64_t& sum_x, int64_t& sum_y) const {
    double fx = 0.0, fy = 0.0;
    uint64_t seq = mouse_at_time_f(target_us, fx, fy);
    sum_x = llround(fx);
    sum_y = llround(fy);
    return seq;
}

uint64_t RawInputCapture::mouse_at_time_f(uint64_t target_us, double& sum_x, double& sum_y) const {
    bool use_acc = using_accel_stream();
    const MouseReport* rb = use_acc ? accel_ring_ : ring_;
    uint64_t newest = (use_acc ? accel_count_ : count_).load(std::memory_order_acquire);
    if (newest == 0) {
        sum_x = 0.0;
        sum_y = 0.0;
        return 0;
    }
    uint64_t oldest = (newest > kRingSize - 2) ? (newest - (kRingSize - 2)) : 1;
    // If target_us is AFTER the newest coalesced CGEventTap packet, bridge seamlessly using 1000Hz IOHID!
    if (use_acc) {
        const MouseReport& top = rb[newest % kRingSize];
        if (target_us > top.us && (target_us - top.us) <= 25000ULL) {
            uint64_t rnewest = count_.load(std::memory_order_acquire);
            if (rnewest > 0) {
                uint64_t roldest = (rnewest > kRingSize - 2) ? (rnewest - (kRingSize - 2)) : 1;
                double rx = double(ring_[rnewest % kRingSize].sum_x);
                double ry = double(ring_[rnewest % kRingSize].sum_y);
                for (uint64_t rs = rnewest; rs >= roldest; --rs) {
                    const MouseReport& rr = ring_[rs % kRingSize];
                    if (rr.us <= target_us || rs == roldest) {
                        rx = double(rr.sum_x);
                        ry = double(rr.sum_y);
                        if (rs < rnewest && rr.us < target_us) {
                            const MouseReport& rn = ring_[(rs + 1) % kRingSize];
                            if (rn.us > rr.us && (rn.us - rr.us) <= 25000ULL && target_us < rn.us) {
                                double t = double(target_us - rr.us) / double(rn.us - rr.us);
                                rx += double(rn.sum_x - rr.sum_x) * t;
                                ry += double(rn.sum_y - rr.sum_y) * t;
                            }
                        }
                        break;
                    }
                }
                double drx = rx - double(last_accel_raw_x_.load(std::memory_order_relaxed));
                double dry = ry - double(last_accel_raw_y_.load(std::memory_order_relaxed));
                if (std::fabs(drx) <= 200.0 && std::fabs(dry) <= 200.0) {
                    sum_x = top.sum_xf + drx * accel_per_raw_x_.load(std::memory_order_relaxed);
                    sum_y = top.sum_yf + dry * accel_per_raw_y_.load(std::memory_order_relaxed);
                    return newest;
                }
            }
        }
    }
    for (uint64_t s = newest; s >= oldest; --s) {
        const MouseReport& r = rb[s % kRingSize];
        if (r.us <= target_us || s == oldest) {
            // Linearly interpolate between bracketing HID packets when inside an active motion span (< 25 ms gap).
            // Eliminates poll-interval staircase jitter during smooth camera pans!
            if (s < newest && r.us < target_us) {
                const MouseReport& nxt = rb[(s + 1) % kRingSize];
                if (nxt.us > r.us && (nxt.us - r.us) <= 25000ULL && target_us < nxt.us) {
                    double t = double(target_us - r.us) / double(nxt.us - r.us);
                    sum_x = r.sum_xf + (nxt.sum_xf - r.sum_xf) * t;
                    sum_y = r.sum_yf + (nxt.sum_yf - r.sum_yf) * t;
                    return s;
                }
            }
            sum_x = r.sum_xf;
            sum_y = r.sum_yf;
            return s;
        }
    }
    const MouseReport& r = rb[newest % kRingSize];
    sum_x = r.sum_xf;
    sum_y = r.sum_yf;
    return newest;
}

void RawInputCapture::mouse_velocity(double& vx, double& vy, uint64_t window_us) const {
    vx = 0.0;
    vy = 0.0;
    bool use_acc = using_accel_stream();
    const MouseReport* rb = use_acc ? accel_ring_ : ring_;
    uint64_t newest = (use_acc ? accel_count_ : count_).load(std::memory_order_acquire);
    if (newest < 2) return;

    const MouseReport& last = rb[newest % kRingSize];
    const MouseReport& prev = rb[(newest - 1) % kRingSize];
    uint64_t now = now_us();
    // Smooth stop decay (handles 125Hz..8000Hz polling rates without on/off velocity jumps!)
    uint64_t gap  = (last.us > prev.us) ? (last.us - prev.us) : 0ULL;
    uint64_t hold = std::max<uint64_t>(std::max<uint64_t>(window_us, 12000ULL),
                                       (gap < 30000ULL) ? (gap * 2) : 16000ULL);
    uint64_t idle_us = (now > last.us) ? (now - last.us) : 0ULL;
    if (idle_us > hold * 2) return;
    double decay = (idle_us <= hold) ? 1.0 : (1.0 - double(idle_us - hold) / double(hold));

    uint64_t cutoff   = (last.us > window_us) ? (last.us - window_us) : 0ULL;
    uint64_t oldest   = (newest > 512) ? (newest - 512) : 1;
    uint64_t base_seq = newest;
    for (uint64_t s = newest - 1; s >= oldest; --s) {
        base_seq = s;
        if (rb[s % kRingSize].us <= cutoff || s == oldest) break;
    }

    const MouseReport& base = rb[base_seq % kRingSize];
    if (last.us <= base.us) return;
    double dt_sec = static_cast<double>(last.us - base.us) * 1e-6;
    if (dt_sec < 1e-4) return;

    vx = ((last.sum_xf - base.sum_xf) / dt_sec) * decay;
    vy = ((last.sum_yf - base.sum_yf) / dt_sec) * decay;
}

void RawInputCapture::mark_game_consumed(uint64_t seq) {
    uint64_t prev = game_took_.load(std::memory_order_relaxed);
    while (prev < seq && !game_took_.compare_exchange_weak(prev, seq, std::memory_order_release)) {
    }
}

StickState RawInputCapture::latest_stick() const {
    return {
        impl_->stick_rx.load(std::memory_order_relaxed),
        impl_->stick_ry.load(std::memory_order_relaxed),
        impl_->stick_us.load(std::memory_order_relaxed),
        impl_->stick_connected.load(std::memory_order_relaxed)
    };
}

void RawInputCapture::set_hotkey_callback(HotkeyCallback cb) {
    std::lock_guard<std::mutex> lk(impl_->hk_mtx);
    impl_->hk_cb = std::move(cb);
}

void RawInputCapture::handle_hid_key(uint32_t usage, bool down) {
    // Track standard USB HID modifier usages (0xE0..0xE7)
    switch (usage) {
        case kHIDUsage_KeyboardLeftControl:
        case kHIDUsage_KeyboardRightControl: impl_->mod_ctrl  = down; return;
        case kHIDUsage_KeyboardLeftAlt:
        case kHIDUsage_KeyboardRightAlt:     impl_->mod_opt   = down; return;
        case kHIDUsage_KeyboardLeftShift:
        case kHIDUsage_KeyboardRightShift:   impl_->mod_shift = down; return;
        case kHIDUsage_KeyboardLeftGUI:
        case kHIDUsage_KeyboardRightGUI:     impl_->mod_cmd   = down; return;
        default: break;
    }
    if (!down) return;

    HotkeyCallback cb;
    {
        std::lock_guard<std::mutex> lk(impl_->hk_mtx);
        cb = impl_->hk_cb;
    }
    if (cb) {
        cb(HotkeyEvent{usage, impl_->mod_ctrl, impl_->mod_opt, impl_->mod_shift, impl_->mod_cmd});
    }
}

} // namespace fw
