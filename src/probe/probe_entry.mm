// Phase 0: Read-Only MetalFX & Cyberpunk 2077 ARM64 Diagnostic Probe (`libMetalFrameWarpProbe.dylib`).
// Guards every Objective-C selector with respondsToSelector: + @try/@catch and logs the exact
// concrete MetalFX runtime methods, textures, formats, and camera matrix availability.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <mach-o/dyld.h>
#import <mach-o/loader.h>
#import <mach-o/getsect.h>
#import <simd/simd.h>

#include <atomic>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_set>

namespace {

static FILE*      g_log = nullptr;
static std::mutex g_log_mtx;
static std::mutex g_swizzle_mtx;
static std::unordered_set<void*> g_swizzled_classes;

static void plog(const char* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_log_mtx);
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    fprintf(stderr, "[FrameWarpProbe] %s\n", buf);
    if (g_log) {
        fprintf(g_log, "[FrameWarpProbe] %s\n", buf);
        fflush(g_log);
    }
}

static bool is_non_identity(simd_float4x4 m) {
    float diff = 0.0f;
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            float exp = (c == r) ? 1.0f : 0.0f;
            diff += fabsf(m.columns[c][r] - exp);
        }
    }
    return diff > 1e-4f;
}

static const char* tex_desc(id<MTLTexture> t, char buf[128]) {
    if (!t) return "nil";
    snprintf(buf, 128, "%lux%lu fmt=%lu usage=0x%lx storage=%lu",
             (unsigned long)t.width, (unsigned long)t.height,
             (unsigned long)t.pixelFormat, (unsigned long)t.usage,
             (unsigned long)t.storageMode);
    return buf;
}

static id<MTLTexture> safe_tex(id obj, SEL sel) {
    if (!obj || ![obj respondsToSelector:sel]) return nil;
    return ((id<MTLTexture> (*)(id, SEL))objc_msgSend)(obj, sel);
}

static BOOL safe_bool(id obj, SEL s1, SEL s2, BOOL defVal) {
    if (!obj) return defVal;
    if (s1 && [obj respondsToSelector:s1]) return ((BOOL (*)(id, SEL))objc_msgSend)(obj, s1);
    if (s2 && [obj respondsToSelector:s2]) return ((BOOL (*)(id, SEL))objc_msgSend)(obj, s2);
    return defVal;
}

static float safe_float(id obj, SEL sel, float defVal) {
    if (!obj || ![obj respondsToSelector:sel]) return defVal;
    return ((float (*)(id, SEL))objc_msgSend)(obj, sel);
}

static simd_float4x4 safe_mat4(id obj, SEL sel, bool* out_ok) {
    if (!obj || ![obj respondsToSelector:sel]) {
        if (out_ok) *out_ok = false;
        return matrix_identity_float4x4;
    }
    if (out_ok) *out_ok = true;
    return ((simd_float4x4 (*)(id, SEL))objc_msgSend)(obj, sel);
}

static void dump_class_methods(Class cls, const char* tag) {
    unsigned int count = 0;
    Method* methods = class_copyMethodList(cls, &count);
    if (!methods) return;
    std::string list;
    for (unsigned int i = 0; i < count; ++i) {
        const char* name = sel_getName(method_getName(methods[i]));
        if (strstr(name, "Texture") || strstr(name, "Depth") || strstr(name, "depth") ||
            strstr(name, "Matrix") || strstr(name, "matrix") || strstr(name, "Plane") ||
            strstr(name, "Field") || strstr(name, "Aspect") || strstr(name, "UI") ||
            strstr(name, "ui") || strstr(name, "encode") || strstr(name, "Jitter") ||
            strstr(name, "jitter") || strstr(name, "Motion") || strstr(name, "motion")) {
            if (!list.empty()) list += ", ";
            list += name;
        }
    }
    free(methods);
    plog("  [%s] %s relevant methods: %s", tag, class_getName(cls), list.c_str());
}

// ============================================================================
// Swizzled MetalFX encodeToCommandBuffer: logging
// ============================================================================
static std::atomic<uint64_t> g_fi_calls{0};
static std::atomic<uint64_t> g_ts_calls{0};
static std::atomic<uint64_t> g_td_calls{0};
static std::atomic<uint64_t> g_present_calls{0};

using EncodeIMP = void (*)(id, SEL, id);
static EncodeIMP g_orig_fi_encode = nullptr;
static EncodeIMP g_orig_ts_encode = nullptr;
static EncodeIMP g_orig_td_encode = nullptr;

static void hook_fi_encode(id self, SEL _cmd, id cmdBuf) {
    @try {
        uint64_t n = g_fi_calls.fetch_add(1, std::memory_order_relaxed);
        if (n == 0 || n == 10 || (n % 120) == 0) {
            char b0[128], b1[128], b2[128], b3[128], b4[128], b5[128];
            bool ok_w2v = false, ok_v2c = false;
            simd_float4x4 w2v = safe_mat4(self, @selector(worldToViewMatrix), &ok_w2v);
            simd_float4x4 v2c = safe_mat4(self, @selector(viewToClipMatrix), &ok_v2c);
            bool has_mats = (ok_w2v && is_non_identity(w2v)) || (ok_v2c && is_non_identity(v2c));
            plog("MTLFXFrameInterpolator[%s] #%llu | color=(%s) prev=(%s) depth=(%s) motion=(%s) ui=(%s) out=(%s) | "
                 "depthRev=%d uiComp=%d near=%.4f far=%.1f fov=%.2f aspect=%.3f dt=%.4f mats=%d (ok=%d,%d)",
                 class_getName([self class]), (unsigned long long)n,
                 tex_desc(safe_tex(self, @selector(colorTexture)), b0),
                 tex_desc(safe_tex(self, @selector(prevColorTexture)), b1),
                 tex_desc(safe_tex(self, @selector(depthTexture)), b2),
                 tex_desc(safe_tex(self, @selector(motionTexture)), b3),
                 tex_desc(safe_tex(self, @selector(uiTexture)), b4),
                 tex_desc(safe_tex(self, @selector(outputTexture)), b5),
                 safe_bool(self, @selector(isDepthReversed), @selector(depthReversed), YES) ? 1 : 0,
                 safe_bool(self, @selector(isUITextureComposited), @selector(uiTextureComposited), NO) ? 1 : 0,
                 safe_float(self, @selector(nearPlane), 0.0f),
                 safe_float(self, @selector(farPlane), 0.0f),
                 safe_float(self, @selector(fieldOfView), 0.0f),
                 safe_float(self, @selector(aspectRatio), 0.0f),
                 safe_float(self, @selector(deltaTime), 0.0f),
                 has_mats ? 1 : 0, ok_w2v ? 1 : 0, ok_v2c ? 1 : 0);
        }
    } @catch (NSException* ex) {
        plog("WARNING: exception in hook_fi_encode: %s", [[ex reason] UTF8String]);
    }
    if (g_orig_fi_encode) g_orig_fi_encode(self, _cmd, cmdBuf);
}

static void hook_ts_encode(id self, SEL _cmd, id cmdBuf) {
    @try {
        uint64_t n = g_ts_calls.fetch_add(1, std::memory_order_relaxed);
        if (n == 0 || n == 10 || (n % 240) == 0) {
            char b0[128], b1[128], b2[128], b3[128];
            plog("MTLFXTemporalScaler[%s] #%llu | color=(%s) depth=(%s) motion=(%s) out=(%s) | depthRev=%d jitter=(%.3f,%.3f)",
                 class_getName([self class]), (unsigned long long)n,
                 tex_desc(safe_tex(self, @selector(colorTexture)), b0),
                 tex_desc(safe_tex(self, @selector(depthTexture)), b1),
                 tex_desc(safe_tex(self, @selector(motionTexture)), b2),
                 tex_desc(safe_tex(self, @selector(outputTexture)), b3),
                 safe_bool(self, @selector(isDepthReversed), @selector(depthReversed), YES) ? 1 : 0,
                 safe_float(self, @selector(jitterOffsetX), 0.0f),
                 safe_float(self, @selector(jitterOffsetY), 0.0f));
        }
    } @catch (NSException* ex) {
        plog("WARNING: exception in hook_ts_encode: %s", [[ex reason] UTF8String]);
    }
    if (g_orig_ts_encode) g_orig_ts_encode(self, _cmd, cmdBuf);
}

static void hook_td_encode(id self, SEL _cmd, id cmdBuf) {
    @try {
        uint64_t n = g_td_calls.fetch_add(1, std::memory_order_relaxed);
        if (n == 0 || n == 10 || (n % 240) == 0) {
            char b0[128], b1[128], b2[128];
            bool ok_w2v = false, ok_v2c = false;
            simd_float4x4 w2v = safe_mat4(self, @selector(worldToViewMatrix), &ok_w2v);
            simd_float4x4 v2c = safe_mat4(self, @selector(viewToClipMatrix), &ok_v2c);
            bool has_mats = (ok_w2v && is_non_identity(w2v)) || (ok_v2c && is_non_identity(v2c));
            plog("MTLFXTemporalDenoisedScaler[%s] #%llu | color=(%s) depth=(%s) out=(%s) | depthRev=%d mats=%d",
                 class_getName([self class]), (unsigned long long)n,
                 tex_desc(safe_tex(self, @selector(colorTexture)), b0),
                 tex_desc(safe_tex(self, @selector(depthTexture)), b1),
                 tex_desc(safe_tex(self, @selector(outputTexture)), b2),
                 safe_bool(self, @selector(isDepthReversed), @selector(depthReversed), YES) ? 1 : 0,
                 has_mats ? 1 : 0);
        }
    } @catch (NSException* ex) {
        plog("WARNING: exception in hook_td_encode: %s", [[ex reason] UTF8String]);
    }
    if (g_orig_td_encode) g_orig_td_encode(self, _cmd, cmdBuf);
}

static void swizzle_encode_once(Class cls, EncodeIMP replacement, EncodeIMP* orig_out, const char* tag) {
    if (!cls) return;
    std::lock_guard<std::mutex> lk(g_swizzle_mtx);
    if (g_swizzled_classes.count((__bridge void*)cls)) return;
    Method m = class_getInstanceMethod(cls, @selector(encodeToCommandBuffer:));
    if (!m) {
        plog("WARNING: %s class %s has no encodeToCommandBuffer:", tag, class_getName(cls));
        return;
    }
    *orig_out = (EncodeIMP)method_setImplementation(m, (IMP)replacement);
    g_swizzled_classes.insert((__bridge void*)cls);
    plog("Swizzled %s::encodeToCommandBuffer: on concrete class %s", tag, class_getName(cls));
    dump_class_methods(cls, tag);
}

// Descriptor factory swizzles
using Factory1IMP = id (*)(id, SEL, id);
using Factory2IMP = id (*)(id, SEL, id, id);
static Factory1IMP g_orig_fi_new1 = nullptr;
static Factory2IMP g_orig_fi_new2 = nullptr;
static Factory1IMP g_orig_ts_new1 = nullptr;
static Factory2IMP g_orig_ts_new2 = nullptr;
static Factory1IMP g_orig_td_new1 = nullptr;
static Factory2IMP g_orig_td_new2 = nullptr;

static id hook_fi_new1(id self, SEL _cmd, id dev) {
    id obj = g_orig_fi_new1(self, _cmd, dev);
    if (obj) {
        MTLFXFrameInterpolatorDescriptor* d = (MTLFXFrameInterpolatorDescriptor*)self;
        plog("Created MTLFXFrameInterpolator: in=%lux%lu out=%lux%lu colorFmt=%lu depthFmt=%lu uiFmt=%lu outFmt=%lu",
             (unsigned long)d.inputWidth, (unsigned long)d.inputHeight,
             (unsigned long)d.outputWidth, (unsigned long)d.outputHeight,
             (unsigned long)d.colorTextureFormat, (unsigned long)d.depthTextureFormat,
             (unsigned long)d.uiTextureFormat, (unsigned long)d.outputTextureFormat);
        swizzle_encode_once([obj class], hook_fi_encode, &g_orig_fi_encode, "MTLFXFrameInterpolator");
    }
    return obj;
}

static id hook_fi_new2(id self, SEL _cmd, id dev, id comp) {
    id obj = g_orig_fi_new2(self, _cmd, dev, comp);
    if (obj) {
        plog("Created MTL4FXFrameInterpolator (Metal 4): class=%s", class_getName([obj class]));
        swizzle_encode_once([obj class], hook_fi_encode, &g_orig_fi_encode, "MTL4FXFrameInterpolator");
    }
    return obj;
}

static id hook_ts_new1(id self, SEL _cmd, id dev) {
    id obj = g_orig_ts_new1(self, _cmd, dev);
    if (obj) swizzle_encode_once([obj class], hook_ts_encode, &g_orig_ts_encode, "MTLFXTemporalScaler");
    return obj;
}

static id hook_ts_new2(id self, SEL _cmd, id dev, id comp) {
    id obj = g_orig_ts_new2(self, _cmd, dev, comp);
    if (obj) swizzle_encode_once([obj class], hook_ts_encode, &g_orig_ts_encode, "MTL4FXTemporalScaler");
    return obj;
}

static id hook_td_new1(id self, SEL _cmd, id dev) {
    id obj = g_orig_td_new1(self, _cmd, dev);
    if (obj) swizzle_encode_once([obj class], hook_td_encode, &g_orig_td_encode, "MTLFXTemporalDenoisedScaler");
    return obj;
}

static id hook_td_new2(id self, SEL _cmd, id dev, id comp) {
    id obj = g_orig_td_new2(self, _cmd, dev, comp);
    if (obj) swizzle_encode_once([obj class], hook_td_encode, &g_orig_td_encode, "MTL4FXTemporalDenoisedScaler");
    return obj;
}

// CAMetalLayer nextDrawable logging
using NextDrawableIMP = id (*)(id, SEL);
static NextDrawableIMP g_orig_next_drawable = nullptr;
static id hook_next_drawable(id self, SEL _cmd) {
    id drawable = g_orig_next_drawable(self, _cmd);
    uint64_t n = g_present_calls.fetch_add(1, std::memory_order_relaxed);
    if (n == 0 || (n % 240) == 0) {
        CAMetalLayer* ml = (CAMetalLayer*)self;
        plog("CAMetalLayer nextDrawable #%llu | size=%.0fx%.0f fmt=%lu fbOnly=%d maxDrawables=%lu displaySync=%d",
             (unsigned long long)n, ml.drawableSize.width, ml.drawableSize.height,
             (unsigned long)ml.pixelFormat, ml.framebufferOnly ? 1 : 0,
             (unsigned long)ml.maximumDrawableCount, ml.displaySyncEnabled ? 1 : 0);
    }
    return drawable;
}

// Locate the actual MH_EXECUTE main game binary (not our DYLD_INSERT_LIBRARIES dylib!)
static void log_main_executable() {
    uint32_t count = _dyld_image_count();
    for (uint32_t i = 0; i < count; ++i) {
        const struct mach_header_64* hdr = (const struct mach_header_64*)_dyld_get_image_header(i);
        if (!hdr || hdr->magic != MH_MAGIC_64 || hdr->filetype != MH_EXECUTE) continue;
        intptr_t slide = _dyld_get_image_vmaddr_slide(i);
        const char* path = _dyld_get_image_name(i);

        char uuid_str[64] = "unknown";
        const uint8_t* ptr = (const uint8_t*)(hdr + 1);
        for (uint32_t c = 0; c < hdr->ncmds; ++c) {
            const struct load_command* lc = (const struct load_command*)ptr;
            if (lc->cmd == LC_UUID) {
                const struct uuid_command* uc = (const struct uuid_command*)lc;
                snprintf(uuid_str, sizeof(uuid_str),
                         "%02X%02X%02X%02X-%02X%02X-%02X%02X-%02X%02X-%02X%02X%02X%02X%02X%02X",
                         uc->uuid[0], uc->uuid[1], uc->uuid[2], uc->uuid[3],
                         uc->uuid[4], uc->uuid[5], uc->uuid[6], uc->uuid[7],
                         uc->uuid[8], uc->uuid[9], uc->uuid[10], uc->uuid[11],
                         uc->uuid[12], uc->uuid[13], uc->uuid[14], uc->uuid[15]);
            }
            ptr += lc->cmdsize;
        }
        plog("Main MH_EXECUTE: %s | UUID=%s | slide=0x%lx", path ? path : "?", uuid_str, (unsigned long)slide);
        return;
    }
}

static void swizzle_method(Class cls, SEL sel, IMP repl, IMP* orig_out) {
    if (!cls) return;
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    *orig_out = method_setImplementation(m, repl);
}

__attribute__((constructor))
static void probe_init() {
    const char* log_path = getenv("FRAMEWARP_PROBE_LOG");
    std::string fallback_log;
    if (!log_path || !log_path[0]) {
        Dl_info di{};
        if (dladdr((const void*)&probe_init, &di) && di.dli_fname) {
            NSString* parent = [[[NSString stringWithUTF8String:di.dli_fname] stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
            fallback_log = [[parent stringByAppendingPathComponent:@"probe.log"] UTF8String];
        } else {
            fallback_log = "/tmp/macos_framewarp_probe.log";
        }
        log_path = fallback_log.c_str();
    }
    g_log = fopen(log_path, "w");
    plog("=== macOS Reflex 2 Frame Warp — Phase 0 Diagnostic Probe Initialized ===");

    log_main_executable();

    swizzle_method(objc_getClass("MTLFXFrameInterpolatorDescriptor"),
                   @selector(newFrameInterpolatorWithDevice:),
                   (IMP)hook_fi_new1, (IMP*)&g_orig_fi_new1);
    swizzle_method(objc_getClass("MTLFXFrameInterpolatorDescriptor"),
                   @selector(newFrameInterpolatorWithDevice:compiler:),
                   (IMP)hook_fi_new2, (IMP*)&g_orig_fi_new2);
    swizzle_method(objc_getClass("MTLFXTemporalScalerDescriptor"),
                   @selector(newTemporalScalerWithDevice:),
                   (IMP)hook_ts_new1, (IMP*)&g_orig_ts_new1);
    swizzle_method(objc_getClass("MTLFXTemporalScalerDescriptor"),
                   @selector(newTemporalScalerWithDevice:compiler:),
                   (IMP)hook_ts_new2, (IMP*)&g_orig_ts_new2);
    swizzle_method(objc_getClass("MTLFXTemporalDenoisedScalerDescriptor"),
                   @selector(newTemporalDenoisedScalerWithDevice:),
                   (IMP)hook_td_new1, (IMP*)&g_orig_td_new1);
    swizzle_method(objc_getClass("MTLFXTemporalDenoisedScalerDescriptor"),
                   @selector(newTemporalDenoisedScalerWithDevice:compiler:),
                   (IMP)hook_td_new2, (IMP*)&g_orig_td_new2);
    swizzle_method(objc_getClass("CAMetalLayer"),
                   @selector(nextDrawable),
                   (IMP)hook_next_drawable, (IMP*)&g_orig_next_drawable);

    plog("MetalFX & CAMetalLayer diagnostic swizzles installed. Play for a few seconds and inspect %s", log_path);
}

} // namespace
