#pragma once
// Real-time raw mouse (IOHIDManager) and controller (GameController) capture on macOS.
// Maintains a lock-free 16384-entry timestamped ring buffer of cumulative mouse counts,
// matching the architecture of chasmlol/reflex2-framewarp-reshade's Arrived buffer.

#include <atomic>
#include <cstdint>
#include <functional>

namespace fw {

// USB HID Keyboard usage codes for modifier-safe hotkeys (works even when game grabs raw input!)
struct HotkeyEvent {
    uint32_t hid_usage = 0; // USB HID Usage Page 0x07 (Keyboard)
    bool     ctrl      = false;
    bool     opt       = false;
    bool     shift     = false;
    bool     cmd       = false;
};
using HotkeyCallback = std::function<void(const HotkeyEvent&)>;

struct MouseReport {
    int64_t  sum_x  = 0;
    int64_t  sum_y  = 0;
    double   sum_xf = 0.0;
    double   sum_yf = 0.0;
    int32_t  dx     = 0;
    int32_t  dy     = 0;
    uint64_t us     = 0;
};

struct StickState {
    float    rx = 0.0f;
    float    ry = 0.0f;
    uint64_t us = 0;
    bool     connected = false;
};

class RawInputCapture {
public:
    static constexpr uint64_t kRingSize = 16384;

    RawInputCapture();
    ~RawInputCapture();

    // Starts the dedicated high-priority IOHIDManager CFRunLoop thread + GameController observer.
    // Returns false if Input Monitoring permission is denied (app-level delta injection still works).
    bool start();
    void stop();

    // Injects a mouse delta directly (used by MetalWarpLab NSEvent fallback or unit tests).
    void inject_mouse_delta(int32_t dx, int32_t dy, uint64_t timestamp_us = 0);

    // Injects a macOS-accelerated mouse delta (e.g. from 1000Hz CGEventTap kCGMouseEventDeltaX/Y).
    void inject_accel_delta(double dx, double dy, uint64_t timestamp_us = 0);

    // Toggle between CGEventTap accelerated stream (matches Cyberpunk NSEvent.deltaX) and raw IOHID counts.
    void set_prefer_accel(bool prefer) { prefer_accel_.store(prefer, std::memory_order_relaxed); }
    bool using_accel_stream() const;
    const char* mouse_source_name() const;

    // Returns the latest sequence number (1-based) and writes the cumulative counts at that point.
    uint64_t latest_mouse(int64_t& sum_x, int64_t& sum_y, uint64_t* out_us = nullptr) const;
    // Full sub-pixel double precision cumulative counts (zero 0.13-deg integer stair-stepping!).
    uint64_t latest_mouse_f(double& sum_x, double& sum_y, uint64_t* out_us = nullptr) const;
    // Direct read of raw IOHIDManager cumulative counts (independent of CGEventTap acceleration!).
    uint64_t latest_raw_mouse(int64_t& sum_x, int64_t& sum_y, uint64_t* out_us = nullptr) const;

    // Returns cumulative mouse counts at a specific sequence number (for Phase 4 Draw Ahead).
    bool mouse_at_seq(uint64_t seq, int64_t& sum_x, int64_t& sum_y, uint64_t* out_us = nullptr) const;

    // Returns cumulative mouse counts as of `target_us` (used for Input Delay & spaced FG aims).
    uint64_t mouse_at_time(uint64_t target_us, int64_t& sum_x, int64_t& sum_y) const;
    // Sub-pixel double cumulative counts with linear timestamp interpolation between bracketing HID reports.
    uint64_t mouse_at_time_f(uint64_t target_us, double& sum_x, double& sum_y) const;

    // Estimates instantaneous mouse count velocity (counts/sec) over the last `window_us` (default 5000 us).
    void mouse_velocity(double& vx, double& vy, uint64_t window_us = 5000) const;

    // Marks the newest report consumed by the game's simulation loop (for Draw Ahead).
    void mark_game_consumed(uint64_t seq);
    uint64_t game_consumed_seq() const { return game_took_.load(std::memory_order_acquire); }

    // Reads the latest GameController right-stick state.
    StickState latest_stick() const;

    // Registers a callback invoked on key-down from IOHIDManager (works in fullscreen games!).
    void set_hotkey_callback(HotkeyCallback cb);
    void handle_hid_key(uint32_t usage, bool down);

    bool hid_active() const { return hid_active_.load(std::memory_order_relaxed); }
    bool accel_active() const { return accel_active_.load(std::memory_order_relaxed); }
    void reenable_event_tap();

private:
    struct Impl;
    Impl* impl_ = nullptr;

    MouseReport           ring_[kRingSize]{};
    std::atomic<uint64_t> count_{0};
    MouseReport           accel_ring_[kRingSize]{};
    std::atomic<uint64_t> accel_count_{0};
    double                accel_accum_x_ = 0.0;
    double                accel_accum_y_ = 0.0;
    std::atomic<int64_t>  last_accel_raw_x_{0};
    std::atomic<int64_t>  last_accel_raw_y_{0};
    std::atomic<double>   accel_per_raw_x_{1.5};
    std::atomic<double>   accel_per_raw_y_{1.5};
    std::atomic<bool>     prefer_accel_{true};
    std::atomic<bool>     accel_active_{false};

    std::atomic<uint64_t> game_took_{0};
    std::atomic<bool>     running_{false};
    std::atomic<bool>     hid_active_{false};
};

} // namespace fw
