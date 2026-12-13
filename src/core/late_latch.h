#pragma once
// Apple Silicon Unified Memory (UMA) Late-Latching GPU Gate.
// Replaces Windows D3D12 ID3D12Fence + Latewarp.MatrixBuffer with:
//   - MTLSharedEvent GPU->CPU arrival signal
//   - QOS_CLASS_USER_INTERACTIVE callback that reads the freshest mouse delta & writes WarpMatricesGPU
//     directly into MTLStorageModeShared coherent memory (zero PCIe copy!)
//   - MTLSharedEvent CPU->GPU gate release + 250ms deadlock failsafe watchdog.

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
struct MTLDevice;
struct MTLCommandBuffer;
struct MTLBuffer;
#endif

#include "core/camera_math.h"
#include "core/config.h"
#include <cstdint>
#include <functional>

namespace fw {

// Callback invoked on the high-priority late-latch queue the instant the GPU reaches the warp pass.
// Must fill `out_mats` and return true if valid (false keeps the fallback matrices written at encode time).
using LateLatchCallback = std::function<bool(WarpMatricesGPU& out_mats, uint64_t now_us)>;

class LateLatchGate {
public:
    static constexpr int kSlotCount = 8;

    LateLatchGate();
    ~LateLatchGate();

#ifdef __OBJC__
    bool init(id<MTLDevice> device);
    void shutdown();

    // Reserves the next UMA matrix buffer slot, writes initial fallback matrices, encodes the
    // GPU->CPU arrival signal and CPU->GPU gate wait into `cmdBuf`, and arms `callback` to
    // overwrite the UMA buffer with fresh matrices right before the GPU executes the warp!
    // Returns the UMA MTLBuffer (192 bytes) to bind as WarpMatrices in the warp compute encoders.
    id<MTLBuffer> arm_and_encode(
        id<MTLCommandBuffer>   cmdBuf,
        const WarpMatricesGPU& initial_mats,
        LateLatchCallback      callback,
        Telemetry*             telemetry = nullptr,
        bool                   enable_gate = true);

    // Non-gated immediate slot write (used when late_latch_enabled is false or in Extra Frames).
    id<MTLBuffer> write_immediate(const WarpMatricesGPU& mats);
#endif

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace fw
