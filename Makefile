CXX      := clang++
PYTHON   := python3
BUILD    := build

ARCHFLAGS := -arch arm64
STDFLAGS  := -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
OBJCFLAGS := -ObjC++ -fobjc-arc
INCLUDES  := -Isrc -I$(BUILD)

COMMON_FRAMEWORKS := -framework Foundation -framework Metal -framework MetalFX \
                     -framework QuartzCore -framework Cocoa -framework IOKit \
                     -framework GameController -framework CoreGraphics -framework CoreVideo \
                     -framework ImageIO

SHADERS := shaders/framewarp.metal shaders/lab_scene.metal
EMBED_HDR := $(BUILD)/embedded_shaders.h

CORE_SRCS := \
	src/core/input_hid.mm \
	src/core/late_latch.mm \
	src/core/warp_engine.mm \
	src/core/extra_frames.mm

CORE_OBJS := $(patsubst src/core/%.mm,$(BUILD)/obj/core/%.o,$(CORE_SRCS))

LAB_BIN      := $(BUILD)/MetalWarpLab
TEST_BIN     := $(BUILD)/test_warp_math
AUTOTEST_BIN := $(BUILD)/fw_autotest
PROBE_LIB    := $(BUILD)/libMetalFrameWarpProbe.dylib
DYLIB_LIB    := $(BUILD)/libMetalFrameWarp.dylib

.PHONY: all lab test autotest probe dylib clean run-test

all: lab test autotest probe dylib

$(BUILD) $(BUILD)/obj/core $(BUILD)/obj/lab $(BUILD)/obj/dylib $(BUILD)/obj/probe $(BUILD)/obj/tests:
	@mkdir -p $@

$(EMBED_HDR): $(SHADERS) scripts/embed_shaders.py | $(BUILD)
	$(PYTHON) scripts/embed_shaders.py $(EMBED_HDR) $(SHADERS)

$(BUILD)/obj/core/%.o: src/core/%.mm $(EMBED_HDR) | $(BUILD)/obj/core
	$(CXX) $(ARCHFLAGS) $(STDFLAGS) $(OBJCFLAGS) $(INCLUDES) -fPIC -c $< -o $@

# Phase 1: Standalone MetalWarpLab application
$(LAB_BIN): $(CORE_OBJS) src/lab/main.mm $(EMBED_HDR) | $(BUILD)
	$(CXX) $(ARCHFLAGS) $(STDFLAGS) $(OBJCFLAGS) $(INCLUDES) \
		$(CORE_OBJS) src/lab/main.mm \
		$(COMMON_FRAMEWORKS) -framework MetalKit \
		-o $@

lab: $(LAB_BIN)

# Automated GPU + CPU verification test
$(TEST_BIN): $(CORE_OBJS) tests/test_warp_math.mm $(EMBED_HDR) | $(BUILD)
	$(CXX) $(ARCHFLAGS) $(STDFLAGS) $(OBJCFLAGS) $(INCLUDES) \
		$(CORE_OBJS) tests/test_warp_math.mm \
		$(COMMON_FRAMEWORKS) \
		-o $@

test: $(TEST_BIN)

$(AUTOTEST_BIN): src/tools/fw_autotest.mm | $(BUILD)
	$(CXX) $(ARCHFLAGS) $(STDFLAGS) $(OBJCFLAGS) \
		src/tools/fw_autotest.mm \
		-framework Foundation -framework Cocoa -framework CoreGraphics -framework ApplicationServices \
		-o $@

autotest: $(AUTOTEST_BIN)

run-test: $(TEST_BIN)
	./$(TEST_BIN)

# Phase 0: Lightweight MetalFX / Metal diagnostic probe dylib
$(PROBE_LIB): src/probe/probe_entry.mm | $(BUILD)
	$(CXX) $(ARCHFLAGS) $(STDFLAGS) $(OBJCFLAGS) $(INCLUDES) -dynamiclib -fPIC \
		src/probe/probe_entry.mm \
		-framework Foundation -framework Metal -framework MetalFX -framework QuartzCore -framework Cocoa \
		-install_name @rpath/libMetalFrameWarpProbe.dylib \
		-o $@

probe: $(PROBE_LIB)

# Phase 2/3/4: Injectable Metal Frame Warp dylib for Cyberpunk 2077 (and MetalFX games)
DYLIB_SRCS := \
	src/dylib/dylib_entry.mm \
	src/dylib/metal_hooks.mm \
	src/dylib/cp2077_arm64.mm

$(DYLIB_LIB): $(CORE_OBJS) $(DYLIB_SRCS) $(EMBED_HDR) | $(BUILD)
	$(CXX) $(ARCHFLAGS) $(STDFLAGS) $(OBJCFLAGS) $(INCLUDES) -dynamiclib -fPIC \
		$(CORE_OBJS) $(DYLIB_SRCS) \
		$(COMMON_FRAMEWORKS) \
		-install_name @rpath/libMetalFrameWarp.dylib \
		-o $@

dylib: $(DYLIB_LIB)

clean:
	rm -rf $(BUILD)
