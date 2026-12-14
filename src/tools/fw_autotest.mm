// Standardized Automated Camera-Sweep Test Driver (`fw_autotest`) for macOS Reflex 2 Frame Warp.
// Drives 250Hz mach_wait_until-paced relative CGEvent mouse movements into Cyberpunk 2077
// while synchronizing named 90 FPS GPU burst captures via /tmp/fw_cmd and /tmp/fw_last_burst.txt.
// Every pattern is strictly zero-sum (sum(dx)==0, sum(dy)==0) so the camera always returns to center!

#import <ApplicationServices/ApplicationServices.h>
#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#include <mach/mach_time.h>

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

static std::atomic<bool> g_stop{false};
static mach_timebase_info_data_t g_tb{};

static void on_signal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

static uint64_t us_to_mach(uint64_t us) {
    return (us * 1000ULL * g_tb.denom) / g_tb.numer;
}

static void sleep_ms(int ms) {
    if (ms <= 0 || g_stop.load()) return;
    uint64_t target = mach_absolute_time() + us_to_mach(uint64_t(ms) * 1000ULL);
    mach_wait_until(target);
}

static void send_fw_cmd(const std::string& cmd) {
    FILE* f = fopen("/tmp/fw_cmd.tmp", "w");
    if (!f) return;
    fprintf(f, "%s\n", cmd.c_str());
    fclose(f);
    rename("/tmp/fw_cmd.tmp", "/tmp/fw_cmd");
}

static bool activate_cyberpunk() {
    @autoreleasepool {
        for (NSRunningApplication* app in [[NSWorkspace sharedWorkspace] runningApplications]) {
            NSString* name = app.localizedName ?: @"";
            NSString* bid  = app.bundleIdentifier ?: @"";
            if ([name containsString:@"Cyberpunk"] || [bid containsString:@"cyberpunk"] ||
                [bid containsString:@"cdprojektred"]) {
                [app activateWithOptions:0];
                return true;
            }
        }
    }
    return false;
}

class MotionDriver {
public:
    MotionDriver() {
        src_ = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        CGEventRef tmp = CGEventCreate(nullptr);
        if (tmp) {
            base_pos_ = CGEventGetLocation(tmp);
            CFRelease(tmp);
        } else {
            base_pos_ = CGPointMake(640, 400);
        }
    }
    ~MotionDriver() {
        if (src_) CFRelease(src_);
    }

    // Post a single relative mouse-moved event at kCGHIDEventTap so BOTH Cyberpunk's NSEvent
    // pipeline and FrameWarp's CGEventTap receive the exact same delta!
    void post_delta(int32_t dx, int32_t dy) {
        if (dx == 0 && dy == 0) return;
        CGEventRef ev = CGEventCreateMouseEvent(src_, kCGEventMouseMoved, base_pos_, kCGMouseButtonLeft);
        if (!ev) return;
        CGEventSetIntegerValueField(ev, kCGMouseEventDeltaX, dx);
        CGEventSetIntegerValueField(ev, kCGMouseEventDeltaY, dy);
        CGEventSetDoubleValueField(ev, kCGMouseEventDeltaX, double(dx));
        CGEventSetDoubleValueField(ev, kCGMouseEventDeltaY, double(dy));
        CGEventPost(kCGHIDEventTap, ev);
        CFRelease(ev);
    }

    // Move by exact integer totals (total_dx, total_dy) smoothly over duration_ms at 250 Hz (4 ms/tick)
    // using Bresenham error diffusion so velocity is glass-constant and total displacement is exact!
    // Optionally triggers `snap <snap_label>` at `snap_at_ms` (>= 0).
    void sweep(int32_t total_dx, int32_t total_dy, int duration_ms,
               int snap_at_ms = -1, const std::string& snap_label = "") {
        constexpr int kTickMs = 4; // 250 Hz
        int ticks = std::max(1, duration_ms / kTickMs);
        double step_x = double(total_dx) / double(ticks);
        double step_y = double(total_dy) / double(ticks);
        double acc_x = 0.0, acc_y = 0.0;
        int32_t sent_x = 0, sent_y = 0;
        bool snapped = false;

        uint64_t tick_mach = us_to_mach(uint64_t(kTickMs) * 1000ULL);
        uint64_t next_t = mach_absolute_time();

        for (int i = 0; i < ticks && !g_stop.load(); ++i) {
            if (snap_at_ms >= 0 && !snapped && (i * kTickMs) >= snap_at_ms) {
                unlink("/tmp/fw_last_burst.txt");
                send_fw_cmd("snap " + snap_label);
                snapped = true;
            }
            acc_x += step_x;
            acc_y += step_y;
            int32_t dx = (i == ticks - 1) ? (total_dx - sent_x) : int32_t(std::lround(acc_x) - sent_x);
            int32_t dy = (i == ticks - 1) ? (total_dy - sent_y) : int32_t(std::lround(acc_y) - sent_y);
            sent_x += dx;
            sent_y += dy;
            post_delta(dx, dy);

            next_t += tick_mach;
            mach_wait_until(next_t);
        }
    }

private:
    CGEventSourceRef src_ = nullptr;
    CGPoint          base_pos_{};
};

static std::string wait_for_file(const char* path, int timeout_ms = 8000) {
    int waited = 0;
    while (waited < timeout_ms && !g_stop.load()) {
        std::ifstream ifs(path);
        if (ifs.good()) {
            std::string line;
            std::getline(ifs, line);
            if (!line.empty()) return line;
        }
        sleep_ms(30);
        waited += 30;
    }
    return "";
}

static bool run_suite(MotionDriver& drv, const std::string& run_prefix, bool use_cgevent) {
    // Counts calibrated against Cyberpunk's verified ~0.130 deg/count:
    //   120 deg/s  -> ~923 counts/s   (554 counts over 600 ms = ~72 deg)
    //   360 deg/s  -> ~2769 counts/s  (1384 counts over 500 ms = ~180 deg)
    //   420 deg/s  -> ~3230 counts/s
    //   +25 deg up -> -192 counts vertically (negative Y = look UP)
    struct TestStep {
        const char* id;
        const char* desc;
    };
    const TestStep tests[] = {
        {"T1_slow_pan",      "120 deg/s steady horizontal pan (baseline sub-pixel tracking)"},
        {"T2_fast_pan",      "360 deg/s fast horizontal pan (high-speed & FI dup handling)"},
        {"T3_whip_reversal", "+420 -> -420 deg/s hard reversal (Draw Ahead reversal / bounce)"},
        {"T4_elevated_pan",  "+25 deg pitched-up 300 deg/s pan (zero horizon roll & pitch drift)"},
        {"T5_stop_settle",   "360 deg/s -> instant dead stop (overshoot & 0.00 px settle lock)"},
    };

    int ok_count = 0;
    for (const auto& t : tests) {
        if (g_stop.load()) break;
        std::string label = run_prefix + "_" + t.id;
        printf("[Autotest] Running %-18s : %s\n", t.id, t.desc);
        fflush(stdout);

        unlink("/tmp/fw_last_burst.txt");
        unlink("/tmp/fw_sweep_done.txt");

        if (!use_cgevent) {
            // Zero-permission, <5us-gap in-process 250Hz synthetic sweep via /tmp/fw_cmd!
            std::string batch;
            if (strcmp(t.id, "T1_slow_pan") == 0) {
                batch = "sweep 554 0 600 180 " + label + "\npause 120\nsweep -554 0 500 -1 -\n";
            } else if (strcmp(t.id, "T2_fast_pan") == 0) {
                batch = "sweep 1384 0 500 140 " + label + "\npause 120\nsweep -1384 0 500 -1 -\n";
            } else if (strcmp(t.id, "T3_whip_reversal") == 0) {
                batch = "sweep 776 0 240 170 " + label + "\nsweep -1292 0 400 -1 -\npause 120\nsweep 516 0 300 -1 -\n";
            } else if (strcmp(t.id, "T4_elevated_pan") == 0) {
                batch = "sweep 0 -192 220 -1 -\npause 160\nsweep 1154 0 500 140 " + label +
                        "\npause 120\nsweep -1154 0 450 -1 -\npause 100\nsweep 0 192 220 -1 -\n";
            } else if (strcmp(t.id, "T5_stop_settle") == 0) {
                batch = "sweep 830 0 300 240 " + label + "\npause 450\nsweep -830 0 450 -1 -\n";
            }
            send_fw_cmd(batch);
            wait_for_file("/tmp/fw_sweep_done.txt", 8000);
        } else {
            if (strcmp(t.id, "T1_slow_pan") == 0) {
                drv.sweep(+554, 0, 600, 180, label);
                sleep_ms(120);
                drv.sweep(-554, 0, 500);
            } else if (strcmp(t.id, "T2_fast_pan") == 0) {
                drv.sweep(+1384, 0, 500, 140, label);
                sleep_ms(120);
                drv.sweep(-1384, 0, 500);
            } else if (strcmp(t.id, "T3_whip_reversal") == 0) {
                drv.sweep(+776, 0, 240, 170, label);
                drv.sweep(-1292, 0, 400);
                sleep_ms(120);
                drv.sweep(+516, 0, 300);
            } else if (strcmp(t.id, "T4_elevated_pan") == 0) {
                drv.sweep(0, -192, 220);
                sleep_ms(160);
                drv.sweep(+1154, 0, 500, 140, label);
                sleep_ms(120);
                drv.sweep(-1154, 0, 450);
                sleep_ms(100);
                drv.sweep(0, +192, 220);
            } else if (strcmp(t.id, "T5_stop_settle") == 0) {
                drv.sweep(+830, 0, 300, 240, label);
                sleep_ms(450);
                drv.sweep(-830, 0, 450);
            }
        }

        std::string saved = wait_for_file("/tmp/fw_last_burst.txt", 5000);
        if (!saved.empty()) {
            printf("           -> Saved %s\n", saved.c_str());
            ok_count++;
        } else {
            printf("           -> [WARN] Timed out waiting for burst (is Cyberpunk unpaused & in-game?)\n");
        }
        sleep_ms(280);
    }
    return ok_count > 0;
}

static void usage(const char* argv0) {
    printf("Usage: %s [--prefix NAME] [--wait-sec N] [--ab-ahead] [--ab-warp] [--cgevent] [--no-activate]\n", argv0);
    printf("  --prefix NAME  : Directory prefix under test_results/snaps/ (default: auto_YYYYMMDD_HHMMSS)\n");
    printf("  --wait-sec N   : Countdown seconds before moving camera (default: 2)\n");
    printf("  --ab-ahead     : Run full 5-test suite at Draw Ahead=0.00 AND 0.65 back-to-back\n");
    printf("  --ab-warp      : Run full 5-test suite with Frame Warp=OFF AND ON back-to-back\n");
    printf("  --cgevent      : Use OS CGEventPost (requires Accessibility) instead of zero-permission in-process sweep\n");
    printf("  --no-activate  : Do not auto-focus Cyberpunk 2077 window\n");
}

} // namespace

int main(int argc, char** argv) {
    mach_timebase_info(&g_tb);
    signal(SIGINT,  on_signal);
    signal(SIGTERM, on_signal);

    time_t tt = time(nullptr);
    struct tm tm_now{};
    localtime_r(&tt, &tm_now);
    char def_prefix[48];
    strftime(def_prefix, sizeof(def_prefix), "auto_%Y%m%d_%H%M%S", &tm_now);

    std::string prefix = def_prefix;
    int  wait_sec      = 2;
    bool ab_ahead      = false;
    bool ab_warp       = false;
    bool use_cgevent   = false;
    bool do_activate   = true;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--prefix") == 0 && i + 1 < argc) {
            prefix = argv[++i];
        } else if (strcmp(argv[i], "--wait-sec") == 0 && i + 1 < argc) {
            wait_sec = std::max(0, atoi(argv[++i]));
        } else if (strcmp(argv[i], "--ab-ahead") == 0) {
            ab_ahead = true;
        } else if (strcmp(argv[i], "--ab-warp") == 0) {
            ab_warp = true;
        } else if (strcmp(argv[i], "--cgevent") == 0) {
            use_cgevent = true;
        } else if (strcmp(argv[i], "--no-activate") == 0) {
            do_activate = false;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    if (use_cgevent && !AXIsProcessTrusted()) {
        fprintf(stderr, "[Autotest] WARNING: Terminal does not appear to have macOS Accessibility permission.\n");
        fprintf(stderr, "           If camera does not move, enable Terminal in System Settings -> Privacy & Security -> Accessibility.\n");
    }

    if (do_activate) {
        if (activate_cyberpunk()) {
            printf("[Autotest] Focused Cyberpunk 2077.\n");
        } else {
            fprintf(stderr, "[Autotest] WARNING: Cyberpunk 2077 process not found! Launch the game and load your save first.\n");
        }
    }

    printf("[Autotest] Starting standardized 5-pattern sweep (%s, prefix=%s) in %d s — hands off mouse!\n",
           use_cgevent ? "CGEventPost" : "in-process 250Hz", prefix.c_str(), wait_sec);
    fflush(stdout);
    sleep_ms(wait_sec * 1000);

    // Quick capability handshake so we detect stale dylibs or paused menus immediately!
    if (!use_cgevent) {
        unlink("/tmp/fw_pong.txt");
        send_fw_cmd("ping");
        std::string pong = wait_for_file("/tmp/fw_pong.txt", 1200);
        if (pong.empty()) {
            fprintf(stderr, "[Autotest] ERROR: Running Cyberpunk instance did not reply to 'ping' (stale dylib build or game not running).\n");
            fprintf(stderr, "           Quit & relaunch Cyberpunk with './scripts/run_test_bundle.sh 5' so the updated dylib is loaded.\n");
            return 2;
        }
        printf("[Autotest] Handshake OK: %s\n", pong.c_str());
        if (pong.find("look=0") != std::string::npos) {
            fprintf(stderr, "[Autotest] ERROR: Phase 4 look_turn hook is OFF (Bundle 1?). Launch with Bundle 5 for in-process sweeps.\n");
            return 2;
        }
    }

    // Pause automatic fast-swipe bursts so they never collide with our timed bursts
    send_fw_cmd("auto_burst 0");
    sleep_ms(120);

    MotionDriver drv;
    if (ab_ahead) {
        printf("\n=== A/B Pass A: Draw Ahead = 0.00 ===\n");
        send_fw_cmd("ahead 0.00");
        sleep_ms(200);
        run_suite(drv, prefix + "_DA00", use_cgevent);

        if (!g_stop.load()) {
            printf("\n=== A/B Pass B: Draw Ahead = 0.65 ===\n");
            send_fw_cmd("ahead 0.65");
            sleep_ms(200);
            run_suite(drv, prefix + "_DA65", use_cgevent);
        }
    } else if (ab_warp) {
        printf("\n=== A/B Pass A: Frame Warp = OFF (Control) ===\n");
        send_fw_cmd("warp 0");
        sleep_ms(200);
        run_suite(drv, prefix + "_WARP0", use_cgevent);

        if (!g_stop.load()) {
            printf("\n=== A/B Pass B: Frame Warp = ON ===\n");
            send_fw_cmd("warp 1");
            sleep_ms(200);
            run_suite(drv, prefix + "_WARP1", use_cgevent);
        }
    } else {
        run_suite(drv, prefix, use_cgevent);
    }

    // Restore automatic burst setting cleanly
    send_fw_cmd("auto_burst 1");
    printf("[Autotest] Done! Run prefix: %s\n", prefix.c_str());
    return 0;
}
