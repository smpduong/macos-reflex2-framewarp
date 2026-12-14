#import "dylib/cp2077_arm64.h"

#import <Foundation/Foundation.h>
#import <mach/mach.h>
#import <mach/mach_vm.h>
#import <mach-o/dyld.h>
#import <mach-o/loader.h>
#import <libkern/OSCacheControl.h>
#import <sys/mman.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace fw {

// Reject any PC-relative ARM64 instruction in the relocated 16-byte prologue so a trampoline
// can NEVER silently jump to or load from a wrong address!
bool is_arm64_pc_relative_insn(uint32_t insn) {
    // ADR / ADRP: bits[28:24] == 10000
    if ((insn & 0x1F000000u) == 0x10000000u) return true;
    // B / BL: bits[30:26] == 00101
    if ((insn & 0x7C000000u) == 0x14000000u) return true;
    // B.cond: bits[31:24] == 01010100
    if ((insn & 0xFF000000u) == 0x54000000u) return true;
    // CBZ / CBNZ: bits[30:25] == 011010
    if ((insn & 0x7E000000u) == 0x34000000u) return true;
    // TBZ / TBNZ: bits[30:25] == 011011
    if ((insn & 0x7E000000u) == 0x36000000u) return true;
    // LDR (literal): bits[29:24] == 011000 (GPR or SIMD/FP)
    if ((insn & 0x3B000000u) == 0x18000000u) return true;
    return false;
}

namespace {

static uint64_t parse_u64_json(id obj) {
    if (!obj) return 0;
    if ([obj isKindOfClass:[NSNumber class]]) {
        return [(NSNumber*)obj unsignedLongLongValue];
    }
    if ([obj isKindOfClass:[NSString class]]) {
        const char* s = [(NSString*)obj UTF8String];
        if (!s || !*s) return 0;
        return strtoull(s, nullptr, 0);
    }
    return 0;
}

static bool verify_prologue(const void* target_addr, NSArray* expected_arr, const char* label) {
    if (!target_addr || ![expected_arr isKindOfClass:[NSArray class]] || expected_arr.count != 4) {
        fprintf(stderr, "[FrameWarp] Phase 4 (%s): missing 4-word prologue guard in offsets JSON.\n", label);
        return false;
    }
    uint32_t actual[4] = {};
    memcpy(actual, target_addr, 16);
    for (int i = 0; i < 4; ++i) {
        uint32_t exp = static_cast<uint32_t>(parse_u64_json(expected_arr[i]));
        if (actual[i] != exp) {
            fprintf(stderr, "[FrameWarp] Phase 4 (%s): prologue word[%d] mismatch (got 0x%08X, expected 0x%08X). Refusing patch.\n",
                    label, i, actual[i], exp);
            return false;
        }
        if (is_arm64_pc_relative_insn(actual[i])) {
            fprintf(stderr, "[FrameWarp] Phase 4 (%s): PC-relative instruction 0x%08X at word[%d]. Refusing patch.\n",
                    label, actual[i], i);
            return false;
        }
    }
    return true;
}

// 16-byte ARM64 absolute jump:
//   LDR X16, #8    (0x58000050)
//   BR  X16        (0xD61F0200)
//   .quad target
static bool install_arm64_detour(void* target_addr, void* detour_fn, void** trampoline_out, const char* label) {
    if (!target_addr || !detour_fn || !trampoline_out) return false;

    uint32_t orig[4] = {};
    memcpy(orig, target_addr, 16);
    for (int i = 0; i < 4; ++i) {
        if (is_arm64_pc_relative_insn(orig[i])) {
            fprintf(stderr, "[FrameWarp] Phase 4 (%s): PC-relative instruction 0x%08X in prologue.\n", label, orig[i]);
            return false;
        }
    }

    // Allocate RWX-toggled trampoline page (MAP_JIT requires allow-jit entitlement via --prepare-sign)
    void* tramp = mmap(nullptr, 16384, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
    if (tramp == MAP_FAILED) {
        fprintf(stderr, "[FrameWarp] Phase 4 (%s): MAP_JIT unavailable (run ./scripts/launch_cp2077.sh --prepare-sign to enable Draw Ahead).\n",
                label);
        return false;
    }

    // Copy original 4 instructions (16 bytes) + jump back to target_addr + 16
    pthread_jit_write_protect_np(0);
    uint32_t* t32 = static_cast<uint32_t*>(tramp);
    memcpy(t32, orig, 16);
    t32[4] = 0x58000050u; // LDR X16, #8
    t32[5] = 0xD61F0200u; // BR X16
    uint64_t ret_addr = reinterpret_cast<uintptr_t>(target_addr) + 16;
    memcpy(&t32[6], &ret_addr, 8);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(tramp, 32);

    // Patch target function prologue (handle 16KB page boundary cleanly)
    uintptr_t addr_u     = reinterpret_cast<uintptr_t>(target_addr);
    vm_address_t page    = addr_u & ~uintptr_t(0x3FFF);
    vm_size_t    prot_sz = ((addr_u + 16) > (page + 0x4000)) ? 0x8000 : 0x4000;
    kern_return_t kr = mach_vm_protect(mach_task_self(), page, prot_sz, FALSE,
                                       VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "[FrameWarp] Phase 4 (%s): mach_vm_protect(RW) failed (%d) — run --prepare-sign to enable Draw Ahead.\n",
                label, kr);
        munmap(tramp, 16384);
        return false;
    }

    uint32_t patch[4];
    patch[0] = 0x58000050u; // LDR X16, #8
    patch[1] = 0xD61F0200u; // BR X16
    uint64_t dst_addr = reinterpret_cast<uintptr_t>(detour_fn);
    memcpy(&patch[2], &dst_addr, 8);
    memcpy(target_addr, patch, 16);

    mach_vm_protect(mach_task_self(), page, prot_sz, FALSE, VM_PROT_READ | VM_PROT_EXECUTE);
    sys_icache_invalidate(target_addr, 16);

    *trampoline_out = tramp;
    return true;
}

static std::string read_main_uuid(uintptr_t* out_base) {
    const struct mach_header_64* hdr = nullptr;
    uint32_t count = _dyld_image_count();
    for (uint32_t i = 0; i < count; ++i) {
        const struct mach_header_64* h = (const struct mach_header_64*)_dyld_get_image_header(i);
        if (h && h->magic == MH_MAGIC_64 && h->filetype == MH_EXECUTE) {
            hdr = h;
            break;
        }
    }
    if (out_base) *out_base = reinterpret_cast<uintptr_t>(hdr);
    if (!hdr) return "";

    const uint8_t* ptr = (const uint8_t*)(hdr + 1);
    for (uint32_t i = 0; i < hdr->ncmds; ++i) {
        const struct load_command* lc = (const struct load_command*)ptr;
        if (lc->cmd == LC_UUID) {
            const struct uuid_command* uc = (const struct uuid_command*)lc;
            char buf[64];
            snprintf(buf, sizeof(buf),
                     "%02X%02X%02X%02X-%02X%02X-%02X%02X-%02X%02X-%02X%02X%02X%02X%02X%02X",
                     uc->uuid[0], uc->uuid[1], uc->uuid[2], uc->uuid[3],
                     uc->uuid[4], uc->uuid[5], uc->uuid[6], uc->uuid[7],
                     uc->uuid[8], uc->uuid[9], uc->uuid[10], uc->uuid[11],
                     uc->uuid[12], uc->uuid[13], uc->uuid[14], uc->uuid[15]);
            return buf;
        }
        ptr += lc->cmdsize;
    }
    return "";
}

// Non-trivial 12-byte struct matching REDengine's EulerAngles {roll, pitch, yaw} so Clang ARM64
// passes the indirect result address in register X8 (verified against 0x2829FCC disassembly!).
struct RedEulerAngles {
    float roll  = 0.0f;
    float pitch = 0.0f;
    float yaw   = 0.0f;
    RedEulerAngles() noexcept = default;
    RedEulerAngles(const RedEulerAngles& o) noexcept : roll(o.roll), pitch(o.pitch), yaw(o.yaw) {}
    RedEulerAngles& operator=(const RedEulerAngles& o) noexcept {
        roll = o.roll; pitch = o.pitch; yaw = o.yaw; return *this;
    }
    ~RedEulerAngles() noexcept {}
};

struct HandedEntry {
    Axes     drawn{};
    Axes     own{};
    double   own_q[4]   = {0, 0, 0, 1};
    double   lead_yaw   = 0.0;
    double   lead_pitch = 0.0;
    double   read_mx    = 0.0;
    double   read_my    = 0.0;
    uint64_t handed_us  = 0;
    uint64_t seq        = 0;
    bool     valid      = false;
};

} // namespace

struct CyberpunkARM64Hooks::Impl {
    Config*          cfg   = nullptr;
    RawInputCapture* input = nullptr;
    std::string      uuid;
    uintptr_t        base  = 0;

    std::atomic<bool>     look_ok{false};
    std::atomic<bool>     cam_ok{false};
    std::atomic<bool>     planes_ok{false};
    std::atomic<uint64_t> reach_us{28000};

    mutable std::mutex mtx;
    LookTelemetry      look{};
    DrawAheadState     ahead{};
    double             fallback_rpc_x = 0.0;
    double             fallback_rpc_y = 0.0;

    // 16-entry ring buffer of recently handed cameras (matches chasmlol's g_handed[16])
    static constexpr size_t kHandedSlots = 16;
    HandedEntry        handed[kHandedSlots]{};
    uint64_t           handed_count = 0;

    double             last_look_mx  = 0.0;
    double             last_look_my  = 0.0;
    bool               has_look_read = false;
    uint32_t           looks_since_cam = 0;
    double             smooth_vx     = 0.0;
    double             smooth_vy     = 0.0;
    double             syn_dx        = 0.0;
    double             syn_dy        = 0.0;

    // Exact macOS ARM64 ABI function pointers (disassembly-verified on UUID 2646BB61-...)
    using LookTurnFn       = RedEulerAngles (*)(void*, float*, float*, void*, void*);
    using SetFrameCameraFn = void* (*)(void*, void*);
    using PlaneCamerasFn   = void* (*)(void*, void*, void*);
    using CameraUpdateFn   = void* (*)(void*);

    LookTurnFn       orig_look_turn   = nullptr;
    SetFrameCameraFn orig_set_cam     = nullptr;
    PlaneCamerasFn   orig_plane_cams  = nullptr;
    CameraUpdateFn   orig_cam_update  = nullptr;
};

static CyberpunkARM64Hooks::Impl* g_cp_impl = nullptr;

// Intercepts REDengine 4's look calculation at 0x2829FCC:
//   X8 = &RedEulerAngles {roll, pitch_deg, yaw_deg}, X0 = self, X1 = step*, X2 = zoom*, X3 = something, X4 = actions.
__attribute__((noinline))
static RedEulerAngles detour_look_turn(void* self, float* step, float* zoom, void* something, void* actions) {
    auto* impl = g_cp_impl;
    RedEulerAngles out = impl->orig_look_turn(self, step, zoom, something, actions);

    static constexpr uint64_t kNames[4] = {
        0xCEA226A8E3DE8737ULL, // CameraMouseX
        0xCEA225A8E3DE8584ULL, // CameraMouseY
        0x88360689A2878182ULL, // CameraX (right stick X)
        0x88360789A2878335ULL  // CameraY (right stick Y)
    };

    double said[4] = {};
    if (actions) {
        const uint8_t* at = nullptr;
        uint32_t count = 0;
        memcpy(&at,    static_cast<const uint8_t*>(actions) + 8,    sizeof(at));
        memcpy(&count, static_cast<const uint8_t*>(actions) + 0x14, sizeof(count));
        for (uint32_t i = 0; at && i < count && i < 1024; ++i, at += 0x30) {
            uint64_t h = 0;
            float v = 0.0f;
            memcpy(&h, at, sizeof(h));
            memcpy(&v, at + 0xC, sizeof(v));
            for (int k = 0; k < 4; ++k) {
                if (h == kNames[k]) said[k] = v;
            }
        }
    }

    double cur_x = 0.0, cur_y = 0.0;
    uint64_t seq = impl->input->latest_mouse_f(cur_x, cur_y);
    impl->input->mark_game_consumed(seq);

    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    double yaw_rad   = double(out.yaw)   * kDegToRad;
    double pitch_rad = double(out.pitch) * kDegToRad;
    bool sticked = (said[2] != 0.0 || said[3] != 0.0);

    std::lock_guard<std::mutex> lk(impl->mtx);
    // Drain any synthetic autotest camera deltas into Cyberpunk's live look_turn output
    // (100% real REDengine camera -> Draw Ahead -> MetalFX -> Frame Warp pipeline, zero OS Accessibility needed!)
    if (impl->syn_dx != 0.0 || impl->syn_dy != 0.0) {
        double sdx = impl->syn_dx;
        double sdy = impl->syn_dy;
        impl->syn_dx = 0.0;
        impl->syn_dy = 0.0;
        constexpr double kDefRpc = -0.0022689280275926284; // -0.130000 deg/cnt (verified CP2077 default)
        double rx = (std::fabs(impl->fallback_rpc_x) > 1e-6)
                        ? impl->fallback_rpc_x
                        : ((std::fabs(impl->look.rad_per_count_x) > 1e-6) ? impl->look.rad_per_count_x : kDefRpc);
        double ry = (std::fabs(impl->fallback_rpc_y) > 1e-6)
                        ? impl->fallback_rpc_y
                        : ((std::fabs(impl->look.rad_per_count_y) > 1e-6) ? impl->look.rad_per_count_y : rx);
        constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
        out.yaw   += float(sdx * rx * kRadToDeg);
        out.pitch += float(sdy * ry * kRadToDeg);
        said[0]   += sdx;
        said[1]   -= sdy;
        yaw_rad    = double(out.yaw)   * kDegToRad;
        pitch_rad  = double(out.pitch) * kDegToRad;
    }
    impl->look.last_look_us = now_us();
    impl->look.look_calls++;
    impl->looks_since_cam++;
    impl->look.zoom = (zoom && *zoom > 0.01f) ? double(*zoom) : 1.0;
    if (!sticked) {
        impl->look.cum_said_x    += said[0];
        impl->look.cum_said_y    += said[1];
        impl->look.cum_yaw_deg   += double(out.yaw);
        impl->look.cum_pitch_deg += double(out.pitch);
    }

    // On macOS, Cyberpunk's CameraMouseX/Y come from NSEvent.deltaX/deltaY (matching CGEventTap!).
    // Note: in REDengine, Y action is flipped relative to screen Y (+Y up vs +Y down).
    if (!sticked && std::fabs(said[0]) >= 0.5 && std::fabs(yaw_rad) > 1e-6) {
        double rpc = yaw_rad / said[0];
        if (std::fabs(rpc) > 1e-5 && std::fabs(rpc) < 0.02) {
            impl->look.rad_per_count_x  = rpc;
            impl->look.mouse_turns_view = true;
        }
    }
    if (!sticked && std::fabs(said[1]) >= 0.5 && std::fabs(pitch_rad) > 1e-6) {
        // Check sign: said[1] = -deltaY, so rad_per_count_y wrt screen deltaY is -pitch_rad / said[1]
        double rpc = -pitch_rad / said[1];
        if (std::fabs(rpc) > 1e-5 && std::fabs(rpc) < 0.02) {
            impl->look.rad_per_count_y  = rpc;
            impl->look.mouse_turns_view = true;
        }
    }
    if (sticked && step && *step > 1e-4f) {
        impl->look.stick_speed_yaw   = yaw_rad   / double(*step);
        impl->look.stick_speed_pitch = pitch_rad / double(*step);
    } else {
        impl->look.stick_speed_yaw   = 0.0;
        impl->look.stick_speed_pitch = 0.0;
    }
    impl->last_look_mx  = cur_x;
    impl->last_look_my  = cur_y;
    impl->has_look_read = true;
    return out;
}

// Intercepts REDengine 4's camera hand-over at 0x522DBC0 to apply Draw Ahead directly to frame + 0x340
// (leaving the game's own gameplay aim untouched, identical to chasmlol/framewarp.cpp!).
static void* detour_set_frame_camera(void* frame, void* camera) {
    auto* impl = g_cp_impl;
    void* res  = impl->orig_set_cam(frame, camera);
    if (!frame || !impl->cfg->enabled.load(std::memory_order_relaxed)) return res;

    // REDengine camera quaternion (x, y, z, w) sits at frame + 0x340 (verified in 0x522B6CC!)
    float* qf = reinterpret_cast<float*>(static_cast<uint8_t*>(frame) + 0x340);
    double q[4] = {qf[0], qf[1], qf[2], qf[3]};
    double len2 = q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3];
    if (std::fabs(len2 - 1.0) > 0.01) return res;

    Axes own = axes_from_redengine_quat(q);
    double pitch = std::asin(std::clamp(own.fwd.z, -1.0, 1.0));
    constexpr double kSteepest = 1.4; // ~80 deg
    bool level = (std::fabs(own.right.z) < 0.02 && std::fabs(pitch) < kSteepest);

    float share = impl->cfg->draw_ahead.load(std::memory_order_relaxed);
    int delay_ms = std::clamp(impl->cfg->input_delay_ms.load(std::memory_order_relaxed), 0, 50);
    uint64_t now = now_us();

    double cur_mx = 0.0, cur_my = 0.0;
    uint64_t last_mouse_us = 0;
    impl->input->latest_mouse_f(cur_mx, cur_my, &last_mouse_us);

    double vx = 0.0, vy = 0.0;
    impl->input->mouse_velocity(vx, vy, 10000);

    double lead_yaw = 0.0, lead_pitch = 0.0;
    double read_mx = cur_mx, read_my = cur_my;

    {
        std::lock_guard<std::mutex> lk(impl->mtx);
        impl->look.cam_calls++;
        // Zero-overshoot velocity filter:
        // - Immediately snap to 0 on mouse stop or direction reversal (eliminates hard-swipe bounce-back!)
        // - Never lag behind deceleration (if user slows down, take the slower speed immediately!)
        // - Light smoothing only during steady/accelerating pans to suppress poll-interval jitter.
        auto filter_vel = [](double prev, double cur) -> double {
            if (std::fabs(cur) < 1e-3 || (prev * cur) < 0.0) return 0.0;
            if (std::fabs(cur) < std::fabs(prev)) return cur;
            return prev * 0.45 + cur * 0.55;
        };
        impl->smooth_vx = filter_vel(impl->smooth_vx, vx);
        impl->smooth_vy = filter_vel(impl->smooth_vy, vy);

        bool allow_ahead = (share > 0.001f && level);
        bool look_fresh  = impl->has_look_read;
        if (impl->look_ok.load(std::memory_order_relaxed)) {
            // Pause Draw Ahead AND refuse stale last_look_mx/my whenever look_turn has been idle >120ms
            // (menus, alt-tab, pause screen). Previously stale pre-menu last_look_mx/my leaked into HandedEntry
            // after menu close, causing an instant +82px snap and permanent 21.9 deg stuck warp while standing still!
            if (impl->look.last_look_us == 0 || (now > impl->look.last_look_us && (now - impl->look.last_look_us) > 120000ULL)) {
                allow_ahead = false;
                look_fresh  = false;
            }
        }
        impl->looks_since_cam = 0;

        bool mouse_idle = (last_mouse_us == 0 || (now > last_mouse_us && (now - last_mouse_us) > 60000ULL));
        if (look_fresh && !mouse_idle) {
            double ux = cur_mx - impl->last_look_mx;
            double uy = cur_my - impl->last_look_my;
            // Guard against cursor jumps accumulated across menu/overlay transitions (>400 counts in 1 frame)
            if (std::fabs(ux) < 400.0 && std::fabs(uy) < 400.0) {
                read_mx = impl->last_look_mx;
                read_my = impl->last_look_my;
            } else {
                allow_ahead = false;
            }
        }

        // CRITICAL: Always prefer fallback_rpc_x/y (measured directly in rad / CGEventTap_count from MetalFX!)
        // because Cyberpunk's internal CameraMouseX action (`said[0]`) is in Retina/internal action units (~2x
        // different from CGEventTap counts), which previously caused 2x Draw Ahead & warp overshoot!
        double rpc_x = (std::fabs(impl->fallback_rpc_x) > 1e-6)
                           ? impl->fallback_rpc_x
                           : (impl->look.mouse_turns_view ? impl->look.rad_per_count_x : 0.0);
        double rpc_y = (std::fabs(impl->fallback_rpc_y) > 1e-6)
                           ? impl->fallback_rpc_y
                           : (impl->look.mouse_turns_view ? impl->look.rad_per_count_y : 0.0);

        double reach_us = double(impl->reach_us.load(std::memory_order_relaxed));
        double ahead_us = double(share) * reach_us - double(delay_ms) * 1000.0;

        if (allow_ahead && ahead_us > 0.0) {
            double ahead_s = ahead_us * 1e-6;
            // Phase-locked Draw Ahead with zero-overshoot velocity filter:
            // unconsumed_x/y is strictly 0 when mouse is idle or look_turn is stale.
            double unconsumed_x = (look_fresh && !mouse_idle) ? (cur_mx - read_mx) : 0.0;
            double unconsumed_y = (look_fresh && !mouse_idle) ? (cur_my - read_my) : 0.0;
            double vel_x = impl->smooth_vx * ahead_s;
            double vel_y = impl->smooth_vy * ahead_s;
            double pred_x = unconsumed_x + vel_x;
            double pred_y = unconsumed_y + vel_y;

            // Cap Draw Ahead at +/- 10 deg yaw / +/- 7 deg pitch: trims ~55-65% of steady-pan borders
            // WITHOUT adding +22 deg of wrong-way lag during rapid left-right flick reversals!
            if (std::fabs(rpc_x) > 1e-6) {
                lead_yaw = std::clamp(pred_x * rpc_x, -0.175, 0.175);
            }
            if (std::fabs(rpc_y) > 1e-6) {
                lead_pitch = std::clamp(pred_y * rpc_y, -0.122, 0.122);
            }
            if (impl->cfg->controller_enabled.load(std::memory_order_relaxed) &&
                (std::fabs(impl->look.stick_speed_yaw) > 1e-5 || std::fabs(impl->look.stick_speed_pitch) > 1e-5)) {
                lead_yaw   = std::clamp(lead_yaw   + impl->look.stick_speed_yaw   * ahead_s, -0.45, 0.45);
                lead_pitch = std::clamp(lead_pitch + impl->look.stick_speed_pitch * ahead_s, -0.35, 0.35);
            }
            // Clamp resulting pitch strictly within +/- steepest
            lead_pitch = std::clamp(pitch + lead_pitch, -kSteepest, kSteepest) - pitch;
            if (std::fabs(lead_yaw) < 1e-5 && std::fabs(lead_pitch) < 1e-5) {
                lead_yaw = lead_pitch = 0.0;
            }
        }

        // Write rotated quaternion into frame's render copy (never touching gameplay camera!)
        Axes drawn = own;
        if (lead_yaw != 0.0 || lead_pitch != 0.0) {
            double qz[4] = {0.0, 0.0, std::sin(lead_yaw * 0.5), std::cos(lead_yaw * 0.5)};
            double qp[4] = {std::sin(lead_pitch * 0.5), 0.0, 0.0, std::cos(lead_pitch * 0.5)};
            double tmp[4], final_q[4];
            quat_mul(qz, q, tmp);
            quat_mul(tmp, qp, final_q);
            qf[0] = float(final_q[0]);
            qf[1] = float(final_q[1]);
            qf[2] = float(final_q[2]);
            qf[3] = float(final_q[3]);
            double written[4] = {qf[0], qf[1], qf[2], qf[3]};
            drawn = axes_from_redengine_quat(written);
        }

        uint64_t seq_now = ++impl->handed_count;
        HandedEntry& he = impl->handed[(seq_now - 1) % CyberpunkARM64Hooks::Impl::kHandedSlots];
        he.drawn      = drawn;
        he.own        = own;
        memcpy(he.own_q, q, sizeof(he.own_q));
        he.lead_yaw   = lead_yaw;
        he.lead_pitch = lead_pitch;
        he.read_mx    = read_mx;
        he.read_my    = read_my;
        he.handed_us  = now;
        he.seq        = seq_now;
        he.valid      = true;

        impl->ahead.lead_yaw   = lead_yaw;
        impl->ahead.lead_pitch = lead_pitch;
        impl->ahead.read_mx    = read_mx;
        impl->ahead.read_my    = read_my;
        impl->ahead.handed_us  = now;
        impl->ahead.seq        = seq_now;
        impl->ahead.drawn_axes = drawn;
        impl->ahead.own_axes   = own;
        impl->ahead.valid      = true;
    }
    return res;
}

// Intercepts REDengine 4's plane camera builder at 0x43E1414 ("Gun held still"):
// Restores the game's own un-predicted quaternion onto weapon plane 2 (frame + 0x810)
// and calls camera_update (0x522ADD4) so the first-person weapon & arms never shake under Draw Ahead!
static void* detour_plane_cameras(void* a, void* b, void* frame) {
    auto* impl = g_cp_impl;
    void* res  = impl->orig_plane_cams(a, b, frame);
    if (!frame || !impl->orig_cam_update || !impl->cfg->gun_held_still.load(std::memory_order_relaxed)) {
        return res;
    }

    // Verified macOS ARM64 offsets from 0x43E1414 disassembly:
    //   Plane 0 (scene):  frame + 0xD0  (stride 0x3A0 = 928 bytes)
    //   Plane 2 (weapon): frame + 0x810 (0xD0 + 0x3A0 * 2)
    uint8_t* scene  = static_cast<uint8_t*>(frame) + 0xD0;
    uint8_t* weapon = static_cast<uint8_t*>(frame) + 0x810;

    // Only touch weapon plane if it currently matches scene plane's orientation (same frame!)
    if (memcmp(scene + 0x10, weapon + 0x10, 16) != 0) return res;

    float sq[4];
    memcpy(sq, scene + 0x10, sizeof(sq));
    double dq[4] = {sq[0], sq[1], sq[2], sq[3]};
    Axes scene_axes = axes_from_redengine_quat(dq);

    double own_q[4] = {};
    bool matched_led = false;
    {
        std::lock_guard<std::mutex> lk(impl->mtx);
        uint64_t total = impl->handed_count;
        for (uint64_t n = 0; n < CyberpunkARM64Hooks::Impl::kHandedSlots && n < total; ++n) {
            const HandedEntry& he = impl->handed[(total - 1 - n) % CyberpunkARM64Hooks::Impl::kHandedSlots];
            if (!he.valid) continue;
            if (norm(he.drawn.fwd - scene_axes.fwd) < 5e-4 &&
                norm(he.drawn.right - scene_axes.right) < 5e-4) {
                if (he.lead_yaw != 0.0 || he.lead_pitch != 0.0) {
                    memcpy(own_q, he.own_q, sizeof(own_q));
                    matched_led = true;
                    impl->look.gun_held_count++;
                }
                break;
            }
        }
    }

    if (matched_led) {
        float back[4] = {float(own_q[0]), float(own_q[1]), float(own_q[2]), float(own_q[3])};
        memcpy(weapon + 0x10, back, sizeof(back));
        impl->orig_cam_update(weapon);
    }
    return res;
}

bool CyberpunkARM64Hooks::init(Config* cfg, RawInputCapture* input, const char* offsets_json_path) {
    impl_ = new Impl();
    impl_->cfg   = cfg;
    impl_->input = input;
    impl_->uuid  = read_main_uuid(&impl_->base);
    g_cp_impl    = impl_;

    if (getenv("FRAMEWARP_DISABLE_PHASE4")) {
        fprintf(stderr, "[FrameWarp] Phase 4 ARM64 hooks disabled via FRAMEWARP_DISABLE_PHASE4.\n");
        return false;
    }

    std::string resolved_path;
    if (offsets_json_path && *offsets_json_path) {
        resolved_path = offsets_json_path;
    } else {
        Dl_info di{};
        if (dladdr((const void*)&is_arm64_pc_relative_insn, &di) && di.dli_fname) {
            NSString* dir = [[NSString stringWithUTF8String:di.dli_fname] stringByDeletingLastPathComponent];
            NSString* p1  = [[dir stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"cp2077_arm64_offsets.json"];
            NSString* p2  = [dir stringByAppendingPathComponent:@"cp2077_arm64_offsets.json"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:p1]) resolved_path = [p1 UTF8String];
            else resolved_path = [p2 UTF8String];
        } else {
            resolved_path = "cp2077_arm64_offsets.json";
        }
    }
    offsets_json_path = resolved_path.c_str();

    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:offsets_json_path]];
    if (!data) {
        fprintf(stderr, "[FrameWarp] Phase 4 offsets file not present (%s); running MetalFX-generic mode.\n",
                offsets_json_path);
        return false;
    }

    NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![root isKindOfClass:[NSDictionary class]]) return false;

    NSString* file_uuid = root[@"uuid"];
    if (!file_uuid || impl_->uuid != [file_uuid UTF8String]) {
        fprintf(stderr, "[FrameWarp] Fail-closed: offsets UUID (%s) != game UUID (%s). Skipping ARM64 hooks.\n",
                file_uuid ? [file_uuid UTF8String] : "none", impl_->uuid.c_str());
        return false;
    }

    // 1. Hook look_turn (0x2829FCC)
    uint64_t look_rva = parse_u64_json(root[@"look_turn_rva"]);
    if (look_rva > 0) {
        void* addr = reinterpret_cast<void*>(impl_->base + look_rva);
        if (verify_prologue(addr, root[@"look_turn_prologue"], "look_turn") &&
            install_arm64_detour(addr, reinterpret_cast<void*>(&detour_look_turn),
                                 reinterpret_cast<void**>(&impl_->orig_look_turn), "look_turn")) {
            impl_->look_ok.store(true);
            impl_->look.look_hooked = true;
            fprintf(stderr, "[FrameWarp] Phase 4: Hooked Cyberpunk look_turn at +0x%llX (X8 sret ABI)\n",
                    (unsigned long long)look_rva);
        }
    }

    // 2. Hook set_frame_camera (0x522DBC0)
    uint64_t cam_rva = parse_u64_json(root[@"set_frame_camera_rva"]);
    if (cam_rva > 0) {
        void* addr = reinterpret_cast<void*>(impl_->base + cam_rva);
        if (verify_prologue(addr, root[@"set_frame_camera_prologue"], "set_frame_camera") &&
            install_arm64_detour(addr, reinterpret_cast<void*>(&detour_set_frame_camera),
                                 reinterpret_cast<void**>(&impl_->orig_set_cam), "set_frame_camera")) {
            impl_->cam_ok.store(true);
            impl_->look.camera_hooked = true;
            fprintf(stderr, "[FrameWarp] Phase 4: Hooked Cyberpunk set_frame_camera (Draw Ahead) at +0x%llX\n",
                    (unsigned long long)cam_rva);
        }
    }

    // 3. Resolve camera_update (0x522ADD4) & hook plane_cameras (0x43E1414) for Gun Held Still
    uint64_t upd_rva    = parse_u64_json(root[@"camera_update_rva"]);
    uint64_t planes_rva = parse_u64_json(root[@"plane_cameras_rva"]);
    if (impl_->cam_ok.load() && upd_rva > 0 && planes_rva > 0) {
        void* upd_addr    = reinterpret_cast<void*>(impl_->base + upd_rva);
        void* planes_addr = reinterpret_cast<void*>(impl_->base + planes_rva);
        if (verify_prologue(upd_addr, root[@"camera_update_prologue"], "camera_update") &&
            verify_prologue(planes_addr, root[@"plane_cameras_prologue"], "plane_cameras")) {
            impl_->orig_cam_update = reinterpret_cast<Impl::CameraUpdateFn>(upd_addr);
            if (install_arm64_detour(planes_addr, reinterpret_cast<void*>(&detour_plane_cameras),
                                     reinterpret_cast<void**>(&impl_->orig_plane_cams), "plane_cameras")) {
                impl_->planes_ok.store(true);
                impl_->look.planes_hooked = true;
                fprintf(stderr, "[FrameWarp] Phase 4: Hooked plane_cameras (+0x%llX) + camera_update (+0x%llX) for Gun Held Still\n",
                        (unsigned long long)planes_rva, (unsigned long long)upd_rva);
            }
        }
    }

    return impl_->look_ok.load() || impl_->cam_ok.load();
}

void CyberpunkARM64Hooks::shutdown() {
    g_cp_impl = nullptr;
    delete impl_;
    impl_ = nullptr;
}

bool CyberpunkARM64Hooks::look_hooked() const   { return impl_ && impl_->look_ok.load(); }
bool CyberpunkARM64Hooks::camera_hooked() const { return impl_ && impl_->cam_ok.load(); }
bool CyberpunkARM64Hooks::planes_hooked() const { return impl_ && impl_->planes_ok.load(); }
std::string CyberpunkARM64Hooks::binary_uuid() const { return impl_ ? impl_->uuid : ""; }

LookTelemetry CyberpunkARM64Hooks::latest_look() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->look;
}

DrawAheadState CyberpunkARM64Hooks::latest_draw_ahead() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->ahead;
}

bool CyberpunkARM64Hooks::match_handed_by_w2v(const simd::float4x4& w2v, DrawAheadState& out) const {
    if (!impl_ || !impl_->cam_ok.load(std::memory_order_relaxed)) return false;
    // Rows 0 and 2 of Cyberpunk's LH worldToViewMatrix are world-space camera right & forward!
    Vec3 w_right = normalize({double(w2v.columns[0][0]), double(w2v.columns[1][0]), double(w2v.columns[2][0])});
    Vec3 w_fwd   = normalize({double(w2v.columns[0][2]), double(w2v.columns[1][2]), double(w2v.columns[2][2])});

    std::lock_guard<std::mutex> lk(impl_->mtx);
    uint64_t total = impl_->handed_count;
    // Find the EXACT best-matching HandedEntry (prevents loose dot>0.9998 from matching an older frame
    // during slow pans and causing backward ref_mx / bouncing!).
    double best_score = 0.0;
    const HandedEntry* best_he = nullptr;
    for (uint64_t n = 0; n < Impl::kHandedSlots && n < total; ++n) {
        const HandedEntry& he = impl_->handed[(total - 1 - n) % Impl::kHandedSlots];
        if (!he.valid) continue;
        double df = dot(he.drawn.fwd, w_fwd);
        double dr = dot(he.drawn.right, w_right);
        if (df > 0.99998 && dr > 0.99998) {
            double score = df + dr;
            if (score > best_score) {
                best_score = score;
                best_he = &he;
            }
        }
    }
    if (best_he) {
        out.lead_yaw   = best_he->lead_yaw;
        out.lead_pitch = best_he->lead_pitch;
        out.read_mx    = best_he->read_mx;
        out.read_my    = best_he->read_my;
        out.handed_us  = best_he->handed_us;
        out.seq        = best_he->seq;
        out.drawn_axes = best_he->drawn;
        out.own_axes   = best_he->own;
        out.valid      = true;
        return true;
    }
    return false;
}

void CyberpunkARM64Hooks::update_reach_us(uint64_t reach_us) {
    if (!impl_) return;
    reach_us = std::clamp<uint64_t>(reach_us, 4000ULL, 100000ULL);
    uint64_t prev = impl_->reach_us.load(std::memory_order_relaxed);
    uint64_t next = (prev * 7 + reach_us) / 8;
    impl_->reach_us.store(next, std::memory_order_relaxed);
}

void CyberpunkARM64Hooks::set_fallback_calibration(double rpc_x, double rpc_y) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->fallback_rpc_x = rpc_x;
    impl_->fallback_rpc_y = rpc_y;
}

void CyberpunkARM64Hooks::inject_synthetic_look(double dx, double dy) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->syn_dx += dx;
    impl_->syn_dy += dy;
}

} // namespace fw
