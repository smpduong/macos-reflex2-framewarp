#import "core/late_latch.h"
#import <dispatch/dispatch.h>
#include <atomic>
#include <cstring>

namespace fw {

struct LateLatchGate::Impl {
    id<MTLDevice>         device         = nil;
    id<MTLSharedEvent>    gpu_arrived    = nil;
    id<MTLSharedEvent>    cpu_release    = nil;
    MTLSharedEventListener* listener     = nil;
    dispatch_queue_t      gate_queue     = nil;
    id<MTLBuffer>         slots[kSlotCount] = {};
    std::atomic<uint64_t> ticket{0};
    std::atomic<bool>     alive{false};
};

LateLatchGate::LateLatchGate() : impl_(new Impl()) {}

LateLatchGate::~LateLatchGate() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool LateLatchGate::init(id<MTLDevice> device) {
    if (!device) return false;
    impl_->device = device;

    impl_->gpu_arrived = [device newSharedEvent];
    impl_->cpu_release = [device newSharedEvent];
    if (!impl_->gpu_arrived || !impl_->cpu_release) return false;

    impl_->gpu_arrived.label = @"FrameWarp.GPUArrived";
    impl_->cpu_release.label = @"FrameWarp.CPURelease";

    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    impl_->gate_queue = dispatch_queue_create("com.macosreflex2.latelatch", attr);
    impl_->listener   = [[MTLSharedEventListener alloc] initWithDispatchQueue:impl_->gate_queue];

    for (int i = 0; i < kSlotCount; ++i) {
        // MTLStorageModeShared + CPUSWriteCombined? Use standard Shared for coherent CPU write + GPU read
        impl_->slots[i] = [device newBufferWithLength:sizeof(WarpMatricesGPU)
                                              options:MTLResourceStorageModeShared];
        if (!impl_->slots[i]) return false;
        impl_->slots[i].label = [NSString stringWithFormat:@"FrameWarp.MatrixSlot%d", i];
    }

    impl_->alive.store(true, std::memory_order_release);
    return true;
}

void LateLatchGate::shutdown() {
    if (!impl_->alive.exchange(false, std::memory_order_acq_rel)) return;
    // Release any potentially waiting GPU gate so shutdown never stalls
    if (impl_->cpu_release) {
        uint64_t t = impl_->ticket.load(std::memory_order_acquire) + 64;
        impl_->cpu_release.signaledValue = t;
    }
    impl_->listener    = nil;
    impl_->gate_queue  = nil;
    impl_->gpu_arrived = nil;
    impl_->cpu_release = nil;
    for (int i = 0; i < kSlotCount; ++i) impl_->slots[i] = nil;
    impl_->device = nil;
}

id<MTLBuffer> LateLatchGate::write_immediate(const WarpMatricesGPU& mats) {
    uint64_t seq  = impl_->ticket.fetch_add(1, std::memory_order_relaxed) + 1;
    id<MTLBuffer> buf = impl_->slots[seq % kSlotCount];
    std::memcpy([buf contents], &mats, sizeof(WarpMatricesGPU));
    return buf;
}

id<MTLBuffer> LateLatchGate::arm_and_encode(
    id<MTLCommandBuffer>   cmdBuf,
    const WarpMatricesGPU& initial_mats,
    LateLatchCallback      callback,
    Telemetry*             telemetry,
    bool                   enable_gate)
{
    uint64_t t = impl_->ticket.fetch_add(1, std::memory_order_acq_rel) + 1;
    id<MTLBuffer> buf = impl_->slots[t % kSlotCount];

    // Always write initial fallback matrices first so even a timeout produces a valid warp!
    std::memcpy([buf contents], &initial_mats, sizeof(WarpMatricesGPU));

    if (!enable_gate || !callback || !impl_->alive.load(std::memory_order_acquire)) {
        return buf;
    }

    id<MTLSharedEvent> release_ev = impl_->cpu_release;
    auto shared_cb = std::make_shared<LateLatchCallback>(std::move(callback));
    auto opened    = std::make_shared<std::atomic<bool>>(false);
    uint64_t armed_us = now_us();

    // Register GPU->CPU arrival interrupt BEFORE encoding the signal
    [impl_->gpu_arrived notifyListener:impl_->listener
                                atValue:t
                                  block:^(id<MTLSharedEvent> /*ev*/, uint64_t /*val*/) {
        if (opened->exchange(true, std::memory_order_acq_rel)) return;

        uint64_t wake_us = now_us();
        WarpMatricesGPU fresh{};
        if ((*shared_cb)(fresh, wake_us)) {
            std::memcpy([buf contents], &fresh, sizeof(WarpMatricesGPU));
        }

        // Open the GPU gate (monotonic advance)
        if (release_ev.signaledValue < t) {
            release_ev.signaledValue = t;
        }

        if (telemetry) {
            uint64_t dt = (wake_us > armed_us) ? (wake_us - armed_us) : 0;
            uint64_t n  = telemetry->late_latch_waits.fetch_add(1, std::memory_order_relaxed) + 1;
            double prev = telemetry->late_latch_avg_us.load(std::memory_order_relaxed);
            double next = (n == 1) ? double(dt) : (prev * 0.92 + double(dt) * 0.08);
            telemetry->late_latch_avg_us.store(next, std::memory_order_relaxed);
        }
    }];

    // 250ms deadlock failsafe watchdog (matches chasmlol's 250ms forced gate open)
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 250LL * NSEC_PER_MSEC), impl_->gate_queue, ^{
        if (!opened->exchange(true, std::memory_order_acq_rel)) {
            if (release_ev.signaledValue < t) {
                release_ev.signaledValue = t;
            }
            if (telemetry) {
                telemetry->late_latch_timeouts.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    // Encode GPU arrival signal followed immediately by GPU wait on CPU release
    [cmdBuf encodeSignalEvent:impl_->gpu_arrived value:t];
    [cmdBuf encodeWaitForEvent:impl_->cpu_release value:t];

    return buf;
}

} // namespace fw
