// Automated Headless GPU + CPU Verification & Benchmark Suite for macOS Reflex 2 Frame Warp.
// Runs directly on the local Apple Silicon GPU via Metal (no display window needed).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/camera_math.h"
#include "core/config.h"
#include "core/input_hid.h"
#include "core/late_latch.h"
#include "core/warp_engine.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace fw;

static int g_failures = 0;
#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] " msg "\n", ##__VA_ARGS__); \
        g_failures++; \
    } else { \
        printf("  [PASS] " msg "\n", ##__VA_ARGS__); \
    } \
} while (0)

static id<MTLTexture> make_rgba8(id<MTLDevice> dev, uint32_t w, uint32_t h, MTLStorageMode mode) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = mode;
    return [dev newTextureWithDescriptor:d];
}

static id<MTLTexture> make_r32f(id<MTLDevice> dev, uint32_t w, uint32_t h, MTLStorageMode mode) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                 width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = mode;
    return [dev newTextureWithDescriptor:d];
}

static void benchmark_resolution(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, MetalWarpEngine& engine,
    uint32_t w, uint32_t h, bool pure_rotation, float edge_blur, const char* label)
{
    id<MTLTexture> colour = make_rgba8(dev, w, h, MTLStorageModePrivate);
    id<MTLTexture> depth  = make_r32f(dev, w, h, MTLStorageModePrivate);
    id<MTLTexture> ui     = make_rgba8(dev, w, h, MTLStorageModePrivate);
    id<MTLTexture> output = make_rgba8(dev, w, h, MTLStorageModePrivate);

    Axes base{};
    Axes target = turned_about_up(base, 0.06, 0.01, {0, 1, 0});
    Vec3 eye0{0, 1.7, 0}, eye1{pure_rotation ? 0.0 : 0.08, 1.7, 0};

    simd::float4x4 proj = make_perspective_rh(75.0f * 3.14159265f / 180.0f, float(w) / float(h), 0.05f, 500.0f, true);
    WarpMatricesGPU mats{};
    build_warp_matrices(mats, make_world_to_view_rh(target, eye1), proj, make_world_to_view_rh(base, eye0), proj);

    WarpRequest req{};
    req.colour           = colour;
    req.depth            = depth;
    req.output           = output;
    req.ui_or_backbuf    = ui;
    req.hud_mode         = HudMode::SeparateStraight;
    req.matrices         = mats;
    req.depth_inverted   = true;
    req.near_plane       = 0.05f;
    req.viewmodel_metres = 0.75f;
    req.pure_rotation    = pure_rotation;
    req.edge_blur        = edge_blur;

    // Warmup
    for (int i = 0; i < 5; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        engine.encode(cb, req);
        [cb commit];
        [cb waitUntilCompleted];
    }

    const int iters = 30;
    double gpu_ms_sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        engine.encode(cb, req);
        [cb commit];
        [cb waitUntilCompleted];
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        gpu_ms_sum += dt;
    }
    printf("  [BENCH] %-42s %ux%u : %.3f ms/warp (GPU)\n", label, w, h, gpu_ms_sum / iters);
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "Metal device found: %s", dev ? [[dev name] UTF8String] : "none");
        if (!dev) return 1;

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        MetalWarpEngine engine;
        bool ok = engine.init(dev);
        CHECK(ok, "MetalWarpEngine initialized (%s)", engine.status().c_str());
        if (!ok) return 1;

        LateLatchGate gate;
        CHECK(gate.init(dev), "LateLatchGate (MTLSharedEvent + UMA buffers) initialized");

        // ------------------------------------------------------------------
        // Test 1: Pure rotation reprojection + HUD preservation + Viewmodel exclusion
        // ------------------------------------------------------------------
        const uint32_t W = 512, H = 512;
        id<MTLTexture> colour = make_rgba8(dev, W, H, MTLStorageModeShared);
        id<MTLTexture> depth  = make_r32f(dev, W, H, MTLStorageModeShared);
        id<MTLTexture> ui     = make_rgba8(dev, W, H, MTLStorageModeShared);
        id<MTLTexture> output = make_rgba8(dev, W, H, MTLStorageModeShared);

        std::vector<uint8_t> col_px(W * H * 4, 0);
        std::vector<float>   dep_px(W * H, 0.005f); // Far background (~10m in reversed-Z with near=0.05)
        std::vector<uint8_t> ui_px(W * H * 4, 0);

        // Put a bright green square beacon at the center of the rendered frame (256, 256) at depth ~10m
        for (uint32_t y = 250; y <= 262; ++y) {
            for (uint32_t x = 250; x <= 262; ++x) {
                size_t i = (y * W + x) * 4;
                col_px[i + 0] = 0;
                col_px[i + 1] = 255;
                col_px[i + 2] = 0;
                col_px[i + 3] = 255;
            }
        }

        // Put a bright red foreground viewmodel block at bottom-right (380..410, 380..410) at distance 0.3m (< 0.75m)
        // Reversed-Z at 0.3m with near=0.05 -> z ≈ 0.05/0.3 = 0.1667 (> threshold 0.05/0.75 = 0.0667)
        for (uint32_t y = 380; y <= 410; ++y) {
            for (uint32_t x = 380; x <= 410; ++x) {
                size_t i = (y * W + x) * 4;
                col_px[i + 0] = 255;
                col_px[i + 1] = 0;
                col_px[i + 2] = 0;
                col_px[i + 3] = 255;
                dep_px[y * W + x] = 0.1667f;
            }
        }

        // Put a pure blue HUD marker at top-left (32, 32)
        {
            size_t i = (32 * W + 32) * 4;
            ui_px[i + 0] = 0;
            ui_px[i + 1] = 0;
            ui_px[i + 2] = 255;
            ui_px[i + 3] = 255;
        }

        MTLRegion reg = MTLRegionMake2D(0, 0, W, H);
        [colour replaceRegion:reg mipmapLevel:0 withBytes:col_px.data() bytesPerRow:W * 4];
        [depth  replaceRegion:reg mipmapLevel:0 withBytes:dep_px.data() bytesPerRow:W * sizeof(float)];
        [ui     replaceRegion:reg mipmapLevel:0 withBytes:ui_px.data()  bytesPerRow:W * 4];

        // Camera turns RIGHT by 8 degrees -> world beacon must shift LEFT in target image!
        Axes base{};
        const double yaw_rad = -8.0 * 3.141592653589793 / 180.0; // RH Y-up: negative angle around +Y turns camera right
        Axes target = turned_about_up(base, yaw_rad, 0.0, {0, 1, 0});
        simd::float4x4 proj = make_perspective_rh(90.0f * 3.14159265f / 180.0f, 1.0f, 0.05f, 500.0f, true);
        simd::float4x4 w2v_base   = make_world_to_view_rh(base, {0, 0, 0});
        simd::float4x4 w2v_target = make_world_to_view_rh(target, {0, 0, 0});

        WarpMatricesGPU stale_mats{};
        build_warp_matrices(stale_mats, w2v_base, proj, w2v_base, proj); // Identity (stale!)

        WarpMatricesGPU fresh_mats{};
        build_warp_matrices(fresh_mats, w2v_target, proj, w2v_base, proj); // Late-latched 8 deg turn!

        Telemetry telemetry{};
        std::atomic<bool> callback_fired{false};

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBuffer> mat_buf = gate.arm_and_encode(
            cb, stale_mats,
            [&](WarpMatricesGPU& out_m, uint64_t /*wake_us*/) -> bool {
                callback_fired.store(true, std::memory_order_release);
                out_m = fresh_mats;
                return true;
            },
            &telemetry, true);

        WarpRequest req{};
        req.colour           = colour;
        req.depth            = depth;
        req.output           = output;
        req.ui_or_backbuf    = ui;
        req.hud_mode         = HudMode::SeparateStraight;
        req.matrix_buffer    = mat_buf;
        req.depth_inverted   = true;
        req.near_plane       = 0.05f;
        req.viewmodel_metres = 0.75f;
        req.pure_rotation    = false; // Exercise full 3D Z-splat + resolve + viewmodel + HUD pipeline!
        req.edge_blur        = 0.0f;
        req.debug_black      = false;

        CHECK(engine.encode(cb, req), "Encoded full warp + late-latch command buffer");
        [cb commit];
        [cb waitUntilCompleted];

        CHECK(callback_fired.load(std::memory_order_acquire),
              "LateLatchGate CPU interrupt fired cleanly (avg wakeup %.1f us, timeouts %llu)",
              telemetry.late_latch_avg_us.load(),
              (unsigned long long)telemetry.late_latch_timeouts.load());
        CHECK(telemetry.late_latch_timeouts.load() == 0, "Zero late-latch gate timeouts");

        std::vector<uint8_t> out_px(W * H * 4, 0);
        [output getBytes:out_px.data() bytesPerRow:W * 4 fromRegion:reg mipmapLevel:0];

        // Compute exact expected screen X of center beacon after 8 deg right turn with 90 deg FOV:
        // ndc_x = -tan(8 deg) / tan(45 deg) = -tan(8 deg) ≈ -0.14054
        // px_x  = (ndc_x * 0.5 + 0.5) * 512 ≈ 220.0
        double expected_x = (-std::tan(8.0 * 3.141592653589793 / 180.0) * 0.5 + 0.5) * W;
        double sum_gx = 0.0, sum_gw = 0.0;
        for (uint32_t x = 0; x < W; ++x) {
            size_t i = (256 * W + x) * 4;
            if (out_px[i + 1] > 180 && out_px[i + 0] < 30) {
                sum_gx += double(x) * out_px[i + 1];
                sum_gw += out_px[i + 1];
            }
        }
        double measured_x = (sum_gw > 0.0) ? (sum_gx / sum_gw) : -1.0;
        CHECK(std::abs(measured_x - expected_x) < 1.25,
              "World beacon reprojected accurately: measured x=%.2f vs expected x=%.2f",
              measured_x, expected_x);

        // Verify HUD marker stayed pinned at (32, 32)
        size_t hud_i = (32 * W + 32) * 4;
        CHECK(out_px[hud_i + 2] > 240 && out_px[hud_i + 0] < 10 && out_px[hud_i + 1] < 10,
              "HUD pixel stayed unwarped at (32, 32): RGB=(%u,%u,%u)",
              out_px[hud_i + 0], out_px[hud_i + 1], out_px[hud_i + 2]);

        // Verify viewmodel stayed pinned at (395, 395)
        size_t vm_i = (395 * W + 395) * 4;
        CHECK(out_px[vm_i + 0] > 240 && out_px[vm_i + 1] < 10 && out_px[vm_i + 2] < 10,
              "Near-depth viewmodel stayed unwarped at (395, 395): RGB=(%u,%u,%u)",
              out_px[vm_i + 0], out_px[vm_i + 1], out_px[vm_i + 2]);

        // Test 1b: Zero-window GPU bitmap-font OSD executes cleanly on output texture
        {
            id<MTLCommandBuffer> ocb = [queue commandBuffer];
            engine.encode_osd(ocb, output, "FW ON | 240 FPS | DA ON");
            [ocb commit];
            [ocb waitUntilCompleted];
            std::vector<uint8_t> osd_px(W * H * 4, 0);
            [output getBytes:osd_px.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            // Check OSD cyan border at (24, 24) and cyan text inside box
            size_t b_i = (24 * W + 24) * 4;
            bool border_ok = (osd_px[b_i + 2] > 100 && osd_px[b_i + 1] > 80);
            int cyan_glyph_px = 0;
            for (uint32_t y = 30; y < 60; ++y) {
                for (uint32_t x = 30; x < 240; ++x) {
                    size_t i = (y * W + x) * 4;
                    if (osd_px[i + 1] > 200 && osd_px[i + 2] > 200 && osd_px[i + 0] < 80) ++cyan_glyph_px;
                }
            }
            CHECK(ocb.status == MTLCommandBufferStatusCompleted && border_ok && cyan_glyph_px > 50,
                  "Zero-window GPU OSD rendered cleanly (%d cyan glyph pixels)", cyan_glyph_px);
        }

        // ------------------------------------------------------------------
        // Test 2: RawInputCapture ring buffer & velocity prediction
        // ------------------------------------------------------------------
        RawInputCapture cap;
        uint64_t t0 = now_us();
        for (int i = 1; i <= 10; ++i) {
            cap.inject_mouse_delta(4, -2, t0 + uint64_t(i) * 1000ULL);
        }
        int64_t sx = 0, sy = 0;
        uint64_t seq = cap.latest_mouse(sx, sy);
        CHECK(seq == 10 && sx == 40 && sy == -20, "RawInputCapture ring buffer sums exact: seq=%llu (%lld, %lld)",
              (unsigned long long)seq, (long long)sx, (long long)sy);
        cap.mouse_at_time(t0 + 5000ULL, sx, sy);
        CHECK(sx == 20 && sy == -10, "RawInputCapture historical time lookup (Input Delay) exact: (%lld, %lld)",
              (long long)sx, (long long)sy);

        // Test 2b: Sub-pixel CGEventTap accelerated mouse accumulation (zero cumulative drift)
        RawInputCapture cap_acc;
        for (int i = 1; i <= 250; ++i) {
            cap_acc.inject_accel_delta(0.4, -0.6, t0 + uint64_t(i) * 1000ULL);
        }
        int64_t ax = 0, ay = 0;
        uint64_t aseq = cap_acc.latest_mouse(ax, ay);
        CHECK(cap_acc.using_accel_stream() && ax == 100 && ay == -150,
              "CGEventTap fractional delta accumulator exact: seq=%llu (%lld, %lld)",
              (unsigned long long)aseq, (long long)ax, (long long)ay);
        int64_t mx_seq = 0, my_seq = 0;
        CHECK(cap_acc.mouse_at_seq(aseq, mx_seq, my_seq) && mx_seq == 100 && my_seq == -150,
              "RawInputCapture mouse_at_seq lookup exact");

        // Test 2c: REDengine Z-up quaternion Draw Ahead math matches turned_about_up to < 1e-6
        {
            double q0[4] = {0.0, 0.0, 0.0, 1.0};
            Axes base_axes = axes_from_redengine_quat(q0);
            double dy = 0.12, dp = -0.07;
            double qz[4] = {0.0, 0.0, std::sin(dy * 0.5), std::cos(dy * 0.5)};
            double qp[4] = {std::sin(dp * 0.5), 0.0, 0.0, std::cos(dp * 0.5)};
            double tmp[4], q_final[4];
            quat_mul(qz, q0, tmp);
            quat_mul(tmp, qp, q_final);
            Axes q_axes   = axes_from_redengine_quat(q_final);
            Axes ref_axes = turned_about_up(base_axes, dy, dp, {0.0, 0.0, 1.0});
            double err = norm(q_axes.fwd - ref_axes.fwd) + norm(q_axes.right - ref_axes.right);
            CHECK(err < 1e-6, "REDengine Z-up Draw Ahead quaternion matches turned_about_up (err=%.2e)", err);
        }

        // Test 2d: Pure-rotation LH infinite reversed-Z homography sign & round-trip (Cyberpunk 2077 matrix)
        {
            simd::float4x4 cp_proj = {0};
            cp_proj.columns[0][0] = 0.92246f;
            cp_proj.columns[1][1] = 1.47594f;
            cp_proj.columns[2][3] = 1.0f;
            cp_proj.columns[3][2] = 0.02f;
            WarpMatricesGPU pm{};
            // Turning LEFT (+5 deg) must shift center world point (0,0,1) to the RIGHT (+X) on screen!
            float dyaw_left = float(5.0 * 3.141592653589793 / 180.0);
            build_pure_rotation_warp_matrices(pm, dyaw_left, 0.0f, cp_proj, cp_proj);
            simd::float4 center_clip = {0.0f, 0.0f, 0.001f, 1.0f};
            simd::float4 mapped      = simd_mul(pm.from_drawn, center_clip);
            float ndc_x = mapped.x / mapped.w;
            float exp_x = std::tan(dyaw_left) * 0.92246f;
            CHECK(std::fabs(ndc_x - exp_x) < 1e-4f && ndc_x > 0.0f,
                  "Cyberpunk LH reversed-Z pure-rotation warp sign & magnitude exact: %.5f vs %.5f",
                  ndc_x, exp_x);
        }

        // Test 2e: ARM64 prologue PC-relative instruction safety check (verifying all 4 Cyberpunk prologues!)
        {
            auto is_pc_rel = [](uint32_t insn) -> bool {
                if ((insn & 0x1F000000u) == 0x10000000u) return true; // ADR/ADRP
                if ((insn & 0x7C000000u) == 0x14000000u) return true; // B/BL
                if ((insn & 0xFF000000u) == 0x54000000u) return true; // B.cond
                if ((insn & 0x7E000000u) == 0x34000000u) return true; // CBZ/CBNZ
                if ((insn & 0x7E000000u) == 0x36000000u) return true; // TBZ/TBNZ
                if ((insn & 0x3B000000u) == 0x18000000u) return true; // LDR literal
                return false;
            };
            const uint32_t cp_prologues[16] = {
                0xD10583FFu, 0x6D0C3BEFu, 0x6D0D33EDu, 0x6D0E2BEBu, // look_turn (0x2829FCC)
                0xD10103FFu, 0xA9024FF4u, 0xA9037BFDu, 0x9100C3FDu, // set_frame_camera (0x522DBC0)
                0x6DB63BEFu, 0x6D0133EDu, 0x6D022BEBu, 0x6D0323E9u, // plane_cameras (0x43E1414)
                0xD105C3FFu, 0xA9136FFCu, 0xA91457F6u, 0xA9154FF4u  // camera_update (0x522ADD4)
            };
            bool all_safe = true;
            for (uint32_t w : cp_prologues) {
                if (is_pc_rel(w)) all_safe = false;
            }
            bool catches_bad = is_pc_rel(0x90000008u) /* ADRP */ &&
                               is_pc_rel(0x94000010u) /* BL */ &&
                               is_pc_rel(0xB4000048u) /* CBZ */ &&
                               is_pc_rel(0x58000050u) /* LDR literal */;
            CHECK(all_safe && catches_bad, "ARM64 trampoline PC-relative guard verified on all 4 Cyberpunk prologues");
        }

        // Test 2f: World-Z-up angle extraction & warp matrix at pitch=+25 deg (ZERO cos(pitch) shrink, ZERO pitch holonomy, ZERO roll!)
        {
            double base_yaw   =  0.4;
            double base_pitch =  25.0 * 3.141592653589793 / 180.0;
            double turn_yaw   =  30.0 * 3.141592653589793 / 180.0;
            Axes id_zup = {{1, 0, 0}, {0, 0, 1}, {0, 1, 0}};
            Axes a0 = turned_about_up(id_zup, base_yaw, base_pitch, {0.0, 0.0, 1.0});
            Axes a1 = turned_about_up(a0, turn_yaw, 0.0, {0.0, 0.0, 1.0});
            simd::float4x4 w0 = make_rot_w2v_lh(a0);
            simd::float4x4 w1 = make_rot_w2v_lh(a1);
            double dy = 0.0, dp = 0.0;
            extract_world_zup_delta(w0, w1, dy, dp);
            CHECK(std::fabs(dy - turn_yaw) < 1e-5 && std::fabs(dp) < 1e-5,
                  "World-Z-up delta at +25 deg pitch exact (dy=%.5f vs %.5f, dp=%.2e, zero holonomy!)",
                  dy, turn_yaw, dp);

            // Verify build_world_zup_rotation_warp_matrices matches exact a0 -> a1 homography (ZERO Dutch-angle roll!)
            simd::float4x4 cp_proj = {0};
            cp_proj.columns[0][0] = 0.92246f;
            cp_proj.columns[1][1] = 1.47594f;
            cp_proj.columns[2][3] = 1.0f;
            cp_proj.columns[3][2] = 0.02f;
            WarpMatricesGPU wm_zup{}, wm_ref{};
            build_world_zup_rotation_warp_matrices(wm_zup, a0, float(turn_yaw), 0.0f, cp_proj, cp_proj);
            build_warp_matrices(wm_ref, w1, cp_proj, w0, cp_proj);
            float max_diff = 0.0f;
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    max_diff = std::max(max_diff, std::fabs(wm_zup.to_drawn.columns[c][r] - wm_ref.to_drawn.columns[c][r]));
                }
            }
            CHECK(max_diff < 1e-4f,
                  "World-Z-up warp matrix matches exact 3D Z-up world camera (max_diff=%.2e, zero horizon roll!)",
                  max_diff);
        }

        // ------------------------------------------------------------------
        // Test 3: Real Apple Silicon GPU Benchmarks (1440p & 4K)
        // ------------------------------------------------------------------
        printf("\n--- GPU Performance Benchmarks on %s ---\n", [[dev name] UTF8String]);
        benchmark_resolution(dev, queue, engine, 2560, 1440, true,  0.0f, "1440p Pure-Rotation + VM + HUD");
        benchmark_resolution(dev, queue, engine, 2560, 1440, false, 0.0f, "1440p Full 3D Z-Splat + Inpaint + HUD");
        benchmark_resolution(dev, queue, engine, 2560, 1440, false, 1.0f, "1440p Full 3D + Edge Blur + HUD");
        benchmark_resolution(dev, queue, engine, 3840, 2160, true,  0.0f, "4K Pure-Rotation + VM + HUD");
        benchmark_resolution(dev, queue, engine, 3840, 2160, false, 0.0f, "4K Full 3D Z-Splat + Inpaint + HUD");

        gate.shutdown();
        engine.shutdown();

        printf("\n=== Summary: %s (%d failures) ===\n", g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
        return g_failures == 0 ? 0 : 1;
    }
}
