#include <metal_stdlib>
using namespace metal;

// ============================================================================
// macOS Reflex 2 Frame Warp — Clean-Room Metal Compute Pipeline
//
// Matrix convention (column-major, column vectors):
//   clip = viewToClip * worldToView * worldPos
//   to_drawn   = VP_rendered * inverse(VP_target)   (target clip -> rendered clip)
//   from_drawn = VP_target   * inverse(VP_rendered) (rendered clip -> target clip)
//   to_prev    = VP_prev     * inverse(VP_target)   (target clip -> prev clip)
// ============================================================================

struct WarpMatrices {
    float4x4 to_drawn;
    float4x4 from_drawn;
    float4x4 to_prev;
};

struct WarpParams {
    uint2    size;            // colour / output resolution
    uint2    depth_size;      // depth texture resolution
    float    depth_inverted;  // 1.0 = reversed-Z (near=1, far=0), 0.0 = standard-Z
    float    near_plane;
    float    viewmodel_z;     // depth threshold for no-warp viewmodel mask (0 = disabled)
    float    pure_rotation;   // 1.0 if camera translation < 1e-4m
    float    edge_blur;       // 0.0 = off, >0 = smear strength
    uint     hud_mode;        // 0=none, 1=separate RGBA UI (straight), 2=separate premul UI, 3=composited (backbuffer+hudless+cover)
    uint     has_prev_frame;  // 1 if prevColorTexture & to_prev are valid
    uint     has_viewmodel;   // 1 if noWarpMask is active
    uint     debug_black;     // 1 = draw pure black where nothing warped (disocclusions/edges)
    float    hud_pq_scale;    // 0 = direct SDR hudless; >0 = Rec.709 linear -> Rec.2020 ST.2084 PQ (paper_white_nits / 10000)
    uint     _pad1;
    uint     _pad2;
};

// Converts Linear Rec.709 scene-referred HDR (MTLFXFrameInterpolator hudless) -> ST.2084 PQ Rec.2020 (Cyberpunk HDR10 backbuf)
inline float3 rec709_to_pq2020(float3 c, float nits_div_10k) {
    float3 lin = max(c, 0.0f);
    float3 p2020 = float3(
        0.6274040f * lin.r + 0.3292820f * lin.g + 0.0433136f * lin.b,
        0.0690970f * lin.r + 0.9195400f * lin.g + 0.0113612f * lin.b,
        0.0163916f * lin.r + 0.0880132f * lin.g + 0.8955950f * lin.b);
    float3 Lm = pow(max(p2020 * nits_div_10k, 0.0f), 0.1593017578125f);
    return pow((0.8359375f + 18.8515625f * Lm) / (1.0f + 18.6875f * Lm), 78.84375f);
}

// Monotonic depth key where CLOSER always maps to LARGER uint32 (0 = empty sentinel).
inline uint encode_depth_key(float z, float depth_inverted) {
    float c = clamp(depth_inverted > 0.5f ? z : (1.0f - z), 0.0f, 1.0f);
    // Reserve 0 for empty; add 1 to any valid depth bit pattern (safe since max float 1.0 = 0x3F800000).
    return as_type<uint>(c) + 1u;
}

inline float decode_depth_key(uint key, float depth_inverted) {
    float c = as_type<float>(key - 1u);
    return depth_inverted > 0.5f ? c : (1.0f - c);
}

inline float2 pixel_to_ndc(float2 p, float2 size) {
    return float2((p.x / size.x) * 2.0f - 1.0f, 1.0f - (p.y / size.y) * 2.0f);
}

inline float2 ndc_to_uv(float2 ndc) {
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

inline float sample_depth_at_uv(texture2d<float, access::sample> depth_tex, float2 uv) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    return depth_tex.sample(s, uv).r;
}

// ============================================================================
// Pass 0: Viewmodel Near-Depth Mask (ports MASK_SOURCE)
// Uses sample() so Depth32Float_Stencil8 (fmt=260), Depth32Float, and R32Float all work identically.
// ============================================================================
kernel void fw_mask_viewmodel(
    texture2d<float, access::sample> depth_tex [[texture(0)]],
    texture2d<float, access::write>  mask_tex  [[texture(1)]],
    constant WarpParams&             params    [[buffer(0)]],
    uint2                            gid       [[thread_position_in_grid]])
{
    if (gid.x >= params.depth_size.x || gid.y >= params.depth_size.y) return;
    float2 uv = (float2(gid) + 0.5f) / float2(params.depth_size);
    float d   = sample_depth_at_uv(depth_tex, uv);
    bool held = false;
    if (params.viewmodel_z > 0.0f) {
        held = (params.depth_inverted > 0.5f) ? (d > params.viewmodel_z) : (d < params.viewmodel_z);
    }
    mask_tex.write(float4(held ? 1.0f : 0.0f, 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// Pass 1: Clear 64-bit Atomic Warp Field
// ============================================================================
kernel void fw_clear_warpfield(
    device ulong*        warp_field [[buffer(0)]],
    constant WarpParams& params     [[buffer(1)]],
    uint2                gid        [[thread_position_in_grid]])
{
    if (gid.x >= params.size.x || gid.y >= params.size.y) return;
    warp_field[gid.y * params.size.x + gid.x] = 0ul;
}

// ============================================================================
// Pass 2: Z-Buffered Forward Warp-Field Splat
// Scatters each non-masked source pixel into target space with atomic closest-depth.
// ============================================================================
kernel void fw_splat_forward(
    texture2d<float, access::sample> depth_tex  [[texture(0)]],
    texture2d<float, access::sample> mask_tex   [[texture(1)]],
    device atomic_ulong*             warp_field [[buffer(0)]],
    constant WarpMatrices&           mats       [[buffer(1)]],
    constant WarpParams&             params     [[buffer(2)]],
    uint2                            gid        [[thread_position_in_grid]])
{
    if (gid.x >= params.size.x || gid.y >= params.size.y) return;

    float2 fsize = float2(params.size);
    float2 uv    = (float2(gid) + 0.5f) / fsize;

    if (params.has_viewmodel != 0u) {
        constexpr sampler ms(coord::normalized, address::clamp_to_edge, filter::nearest);
        if (mask_tex.sample(ms, uv).r > 0.5f) {
            return; // Exclude viewmodel from world splat so background behind it is cleanly exposed.
        }
    }

    float s_depth = sample_depth_at_uv(depth_tex, uv);
    float2 s_ndc  = pixel_to_ndc(float2(gid) + 0.5f, fsize);
    float4 t_clip = mats.from_drawn * float4(s_ndc, s_depth, 1.0f);
    if (t_clip.w <= 1e-6f) return;

    float3 t_ndc = t_clip.xyz / t_clip.w;
    if (t_ndc.x < -1.0f || t_ndc.x > 1.0f || t_ndc.y < -1.0f || t_ndc.y > 1.0f) return;

    float2 t_px = ndc_to_uv(t_ndc.xy) * fsize;
    int2   ti   = int2(floor(t_px));
    if (ti.x < 0 || ti.y < 0 || ti.x >= int(params.size.x) || ti.y >= int(params.size.y)) return;

    uint d_key   = encode_depth_key(t_ndc.z, params.depth_inverted);
    ulong packed = (ulong(d_key) << 32) | (ulong(gid.y & 0xFFFFu) << 16) | ulong(gid.x & 0xFFFFu);
    uint idx     = uint(ti.y) * params.size.x + uint(ti.x);
    atomic_max_explicit(&warp_field[idx], packed, memory_order_relaxed);
}

// ============================================================================
// Pass 3: Hybrid Forward-Guided Backward Resolve + Disocclusion Inpainting
// ============================================================================
constant int2 kSearchDirs[8] = {
    int2( 1,  0), int2(-1,  0), int2( 0,  1), int2( 0, -1),
    int2( 1,  1), int2(-1,  1), int2( 1, -1), int2(-1, -1)
};

kernel void fw_resolve_and_inpaint(
    texture2d<float, access::sample> colour_tex   [[texture(0)]],
    texture2d<float, access::sample> depth_tex    [[texture(1)]],
    texture2d<float, access::sample> prev_tex     [[texture(2)]],
    texture2d<float, access::sample> mask_tex     [[texture(3)]],
    texture2d<float, access::write>  out_tex      [[texture(4)]],
    texture2d<float, access::write>  hole_tex     [[texture(5)]],
    const device ulong*              warp_field   [[buffer(0)]],
    constant WarpMatrices&           mats         [[buffer(1)]],
    constant WarpParams&             params       [[buffer(2)]],
    uint2                            gid          [[thread_position_in_grid]])
{
    if (gid.x >= params.size.x || gid.y >= params.size.y) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nst(coord::normalized, address::clamp_to_edge, filter::nearest);

    float2 fsize = float2(params.size);
    float2 p     = float2(gid) + 0.5f;
    float2 t_ndc = pixel_to_ndc(p, fsize);
    uint   idx   = gid.y * params.size.x + gid.x;

    // Fast exact homography path for pure camera rotation (no translation parallax).
    // Even with pure rotation, if a pixel back-projects onto an excluded viewmodel, it is a hole!
    if (params.pure_rotation > 0.5f) {
        float far_z   = (params.depth_inverted > 0.5f) ? 0.001f : 0.999f;
        float4 s_clip = mats.to_drawn * float4(t_ndc, far_z, 1.0f);
        if (s_clip.w > 1e-6f) {
            float2 s_ndc = s_clip.xy / s_clip.w;
            if (abs(s_ndc.x) <= 1.0f && abs(s_ndc.y) <= 1.0f) {
                float2 s_uv = ndc_to_uv(s_ndc);
                bool hit_vm = (params.has_viewmodel != 0u) && (mask_tex.sample(nst, s_uv).r > 0.5f);
                if (!hit_vm) {
                    float4 c = colour_tex.sample(lin, s_uv);
                    out_tex.write(c, gid);
                    hole_tex.write(float4(0.0f), gid);
                    return;
                }
            } else {
                // Outside rendered screen frustum (edge strip uncovered by rotation)
                if (params.debug_black != 0u) {
                    out_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
                    hole_tex.write(float4(1.0f), gid);
                    return;
                }
                // Try temporal history first (pulls REAL 3D scene pixels from previous completed frame!)
                if (params.has_prev_frame != 0u) {
                    float4 p_clip = mats.to_prev * float4(t_ndc, far_z, 1.0f);
                    if (p_clip.w > 1e-6f) {
                        float2 p_ndc = p_clip.xy / p_clip.w;
                        if (abs(p_ndc.x) <= 0.996f && abs(p_ndc.y) <= 0.996f) {
                            float2 p_uv = ndc_to_uv(p_ndc);
                            out_tex.write(prev_tex.sample(lin, p_uv), gid);
                            hole_tex.write(float4(0.25f), gid);
                            return;
                        }
                    }
                }
                // Seamless multi-tap inward peripheral fill (never stretches a harsh 1px racing stripe!)
                float2 raw_uv  = ndc_to_uv(s_ndc);
                // Mirror-reflected 2D progressive Gaussian/bokeh fill (ZERO horizontal barcode stripes at ANY angle!):
                // Unlike clamp-to-edge (which repeats the same border column across wide 20-35 deg flicks),
                // reflecting raw_uv inward + growing 2D blur with over_uv dissolves uncovered borders into
                // natural peripheral motion blur!
                float2 clmp_uv = clamp(raw_uv, float2(1.5f) / fsize, 1.0f - float2(1.5f) / fsize);
                float  over_uv = length(raw_uv - clmp_uv);
                // Mirror-reflect outside [0, 1] back into [0, 1] smoothly
                float2 mir_uv  = abs(fract((raw_uv + 1.0f) * 0.5f) * 2.0f - 1.0f);
                mir_uv = clamp(mir_uv, float2(1.5f) / fsize, 1.0f - float2(1.5f) / fsize);
                float  aspect  = fsize.x / max(fsize.y, 1.0f);
                float  r_x     = clamp(over_uv * 0.75f, 2.0f / fsize.x, 0.16f);
                float  r_y     = r_x * aspect;
                // Blend seamlessly from exact border at over_uv=0 into mirrored+blurred periphery
                float2 c_uv    = mix(clmp_uv, mir_uv, smoothstep(0.0f, 0.035f, over_uv));
                float3 acc = colour_tex.sample(lin, c_uv).rgb * 0.16f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( r_x,   0.0f), float2(0.0f), float2(1.0f))).rgb * 0.10f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2(-r_x,   0.0f), float2(0.0f), float2(1.0f))).rgb * 0.10f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( 0.0f,  r_y), float2(0.0f), float2(1.0f))).rgb * 0.10f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( 0.0f, -r_y), float2(0.0f), float2(1.0f))).rgb * 0.10f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( r_x * 0.707f,  r_y * 0.707f), float2(0.0f), float2(1.0f))).rgb * 0.07f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2(-r_x * 0.707f,  r_y * 0.707f), float2(0.0f), float2(1.0f))).rgb * 0.07f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( r_x * 0.707f, -r_y * 0.707f), float2(0.0f), float2(1.0f))).rgb * 0.07f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2(-r_x * 0.707f, -r_y * 0.707f), float2(0.0f), float2(1.0f))).rgb * 0.07f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( r_x * 1.6f,   0.0f), float2(0.0f), float2(1.0f))).rgb * 0.04f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2(-r_x * 1.6f,   0.0f), float2(0.0f), float2(1.0f))).rgb * 0.04f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( 0.0f,  r_y * 1.6f), float2(0.0f), float2(1.0f))).rgb * 0.04f;
                acc += colour_tex.sample(lin, clamp(c_uv + float2( 0.0f, -r_y * 1.6f), float2(0.0f), float2(1.0f))).rgb * 0.04f;
                // Subtle peripheral vignette only deep inside wide uncovered regions (>6% past border)
                float vig = 1.0f - 0.25f * smoothstep(0.05f, 0.28f, over_uv);
                out_tex.write(float4(acc * vig, 1.0f), gid);
                hole_tex.write(float4(1.0f), gid);
                return;
            }
        }
    }

    // General 3D depth-reprojection path (translation / parallax / 3rd-person orbit / viewmodel holes)
    ulong entry = warp_field[idx];
    uint  best_key = uint(entry >> 32);

    // Check 3x3 neighborhood for 1-pixel magnification micro-cracks vs real holes
    bool resolved = (best_key != 0u);
    float target_z = 0.0f;

    if (resolved) {
        target_z = decode_depth_key(best_key, params.depth_inverted);
    } else {
        // Gather 3x3 neighborhood depth keys to detect 1px cracks on continuous surfaces
        uint n_min = 0xFFFFFFFFu;
        uint n_max = 0u;
        uint n_count = 0u;
        float z_sum = 0.0f;
        int w = int(params.size.x);
        int h = int(params.size.y);
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = int(gid.y) + dy;
            if (ny < 0 || ny >= h) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = int(gid.x) + dx;
                if (nx < 0 || nx >= w) continue;
                uint nk = uint(warp_field[uint(ny) * params.size.x + uint(nx)] >> 32);
                if (nk != 0u) {
                    n_min = min(n_min, nk);
                    n_max = max(n_max, nk);
                    z_sum += decode_depth_key(nk, params.depth_inverted);
                    n_count++;
                }
            }
        }
        // If surrounded by >= 3 valid neighbors with tight depth agreement, it's a surface crack, not a hole
        if (n_count >= 3u) {
            float z_near = decode_depth_key(n_max, params.depth_inverted);
            float z_far  = decode_depth_key(n_min, params.depth_inverted);
            if (abs(z_near - z_far) < max(0.015f, max(z_near, z_far) * 0.08f)) {
                target_z = z_sum / float(n_count);
                resolved = true;
            }
        }
    }

    if (resolved) {
        float4 s_clip = mats.to_drawn * float4(t_ndc, target_z, 1.0f);
        if (s_clip.w > 1e-6f) {
            float2 s_ndc = s_clip.xy / s_clip.w;
            if (abs(s_ndc.x) <= 1.0f && abs(s_ndc.y) <= 1.0f) {
                float2 s_uv = ndc_to_uv(s_ndc);
                bool hit_vm = (params.has_viewmodel != 0u) && (mask_tex.sample(nst, s_uv).r > 0.5f);
                if (!hit_vm) {
                    out_tex.write(colour_tex.sample(lin, s_uv), gid);
                    hole_tex.write(float4(0.0f), gid);
                    return;
                }
            }
        }
    }

    // ---- True Disocclusion Hole or Screen-Edge Strip ----
    if (params.debug_black != 0u) {
        out_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        hole_tex.write(float4(1.0f), gid);
        return;
    }

    // Estimate farthest (background) depth around the hole by searching radially in 8 directions.
    // Biasing strictly toward farther depth prevents foreground objects from bleeding into holes!
    uint   farthest_key = 0xFFFFFFFFu;
    float3 accum_rgb    = float3(0.0f);
    float  accum_w      = 0.0f;
    int    w            = int(params.size.x);
    int    h            = int(params.size.y);

    // Collect candidate border hits in 8 rays
    uint   hit_keys[8];
    float3 hit_cols[8];
    float  hit_dist[8];
    int    hits = 0;

    for (int d = 0; d < 8; ++d) {
        for (int step = 1; step <= 24; ++step) {
            int r = (step <= 8) ? step : (8 + (step - 8) * 3);
            int2 q = int2(gid) + kSearchDirs[d] * r;
            if (q.x < 0 || q.y < 0 || q.x >= w || q.y >= h) break;
            ulong e = warp_field[uint(q.y) * params.size.x + uint(q.x)];
            uint  k = uint(e >> 32);
            if (k != 0u) {
                uint sx = uint(e & 0xFFFFul);
                uint sy = uint((e >> 16) & 0xFFFFul);
                float2 suv = (float2(sx, sy) + 0.5f) / fsize;
                hit_keys[hits] = k;
                hit_cols[hits] = colour_tex.sample(lin, suv).rgb;
                hit_dist[hits] = float(r);
                farthest_key   = min(farthest_key, k);
                hits++;
                break;
            }
        }
    }

    // Attempt temporal history reprojection using the estimated background depth first!
    if (params.has_prev_frame != 0u && hits > 0) {
        float bg_z    = decode_depth_key(farthest_key, params.depth_inverted);
        float4 p_clip = mats.to_prev * float4(t_ndc, bg_z, 1.0f);
        if (p_clip.w > 1e-6f) {
            float2 p_ndc = p_clip.xy / p_clip.w;
            if (abs(p_ndc.x) <= 1.0f && abs(p_ndc.y) <= 1.0f) {
                float2 p_uv = ndc_to_uv(p_ndc);
                out_tex.write(prev_tex.sample(lin, p_uv), gid);
                hole_tex.write(float4(0.5f), gid);
                return;
            }
        }
    }

    if (hits > 0) {
        float bg_z = decode_depth_key(farthest_key, params.depth_inverted);
        for (int i = 0; i < hits; ++i) {
            float zi = decode_depth_key(hit_keys[i], params.depth_inverted);
            // Strongly penalize foreground samples closer than the background depth
            float dz = abs(zi - bg_z);
            float depth_w = exp(-dz * 120.0f);
            float dist_w  = 1.0f / (hit_dist[i] + 1.0f);
            float weight  = (depth_w + 0.02f) * dist_w;
            accum_rgb += hit_cols[i] * weight;
            accum_w   += weight;
        }
        out_tex.write(float4(accum_rgb / max(accum_w, 1e-5f), 1.0f), gid);
        hole_tex.write(float4(1.0f), gid);
        return;
    }

    // Fallback for far outside frustum (wide Zoom Out or massive flick): clamp far-plane reprojection
    float far_z   = (params.depth_inverted > 0.5f) ? 0.001f : 0.999f;
    float4 s_clip = mats.to_drawn * float4(t_ndc, far_z, 1.0f);
    float2 s_ndc  = (s_clip.w > 1e-6f) ? (s_clip.xy / s_clip.w) : (t_ndc * 4.0f);
    float2 suv    = clamp(ndc_to_uv(s_ndc), float2(0.5f) / fsize, 1.0f - float2(0.5f) / fsize);
    out_tex.write(colour_tex.sample(lin, suv), gid);
    hole_tex.write(float4(1.0f), gid);
}

// ============================================================================
// Pass 4: Hole-Only Softening + Optional Edge Blur (ports SMEAR_SOURCE)
// ============================================================================
kernel void fw_edge_and_hole_refine(
    texture2d<float, access::sample> in_tex    [[texture(0)]],
    texture2d<float, access::sample> hole_tex  [[texture(1)]],
    texture2d<float, access::sample> cover_tex [[texture(2)]],
    texture2d<float, access::write>  out_tex   [[texture(3)]],
    constant WarpMatrices&           mats      [[buffer(0)]],
    constant WarpParams&             params    [[buffer(1)]],
    uint2                            gid       [[thread_position_in_grid]])
{
    if (gid.x >= params.size.x || gid.y >= params.size.y) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nst(coord::normalized, address::clamp_to_edge, filter::nearest);

    float2 fsize = float2(params.size);
    float2 at    = float2(gid) + 0.5f;
    float2 uv    = at / fsize;

    float4 here  = in_tex.sample(nst, uv);
    float  hole  = hole_tex.sample(nst, uv).r;

    if (params.debug_black != 0u) {
        out_tex.write(here, gid);
        return;
    }

    // 1. Light hole-only feathering (only touches inpainted interior holes, never crisp valid pixels)
    float3 rgb = here.rgb;
    if (hole > 0.75f && params.edge_blur <= 0.001f) {
        float3 sum = rgb * 2.0f;
        float  w   = 2.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float2 q_uv = (at + float2(dx, dy) * 2.0f) / fsize;
                sum += in_tex.sample(lin, q_uv).rgb;
                w   += 1.0f;
            }
        }
        rgb = sum / w;
    }

    // 2. Optional directional edge blur (direct port of chasmlol's SMEAR_SOURCE)
    if (params.edge_blur > 0.001f) {
        float2 ndc  = pixel_to_ndc(at, fsize);
        float far_z = (params.depth_inverted > 0.5f) ? 0.001f : 0.999f;
        float4 from = mats.to_drawn * float4(ndc, far_z, 1.0f);
        float2 came = (from.w > 1e-6f) ? (from.xy / from.w) : (ndc * 4.0f);
        float2 moved = float2(came.x - ndc.x, ndc.y - came.y) * fsize * 0.5f;
        float  shift = length(moved);
        float  over  = max((abs(came.x) - 1.0f) * fsize.x, (abs(came.y) - 1.0f) * fsize.y) * 0.5f;
        // Tight feather band (<=8px) so crisp valid interior pixels are NEVER blurred!
        float  soft  = clamp(shift * 0.04f, 2.0f, 8.0f);
        float  covered = (params.hud_mode == 3u || params.hud_mode == 4u) ? cover_tex.sample(nst, uv).a : 0.0f;
        float  made_up = smoothstep(-soft, soft, over) * (1.0f - covered);

        if (made_up > 0.001f && shift >= 0.5f) {
            float2 inward = -moved / shift;
            float  reach  = min(max(shift, over) * (0.35f + params.edge_blur * 0.65f), 140.0f);
            float  noise  = fract(52.9829189f * fract(dot(at, float2(0.06711056f, 0.00583715f))));
            float3 sum    = float3(0.0f);
            float  weight = 0.0f;
            for (int i = 0; i < 16; ++i) {
                float2 p_s = at + inward * reach * ((float(i) + noise) / 16.0f * 1.5f - 0.5f);
                float2 q_uv = clamp(p_s / fsize, float2(0.0f), float2(1.0f));
                float  cw = 1.0f - ((params.hud_mode == 3u || params.hud_mode == 4u) ? cover_tex.sample(nst, q_uv).a : 0.0f);
                sum    += in_tex.sample(lin, q_uv).rgb * cw;
                weight += cw;
            }
            float3 smear = (weight > 0.01f) ? (sum / weight) : rgb;
            rgb = mix(rgb, smear, made_up);
        }
    }

    out_tex.write(float4(rgb, here.a), gid);
}

// ============================================================================
// Pass 5: HUD Cover Extraction + Clean Source Synthesis (SDR + HDR10 PQ Rec.2020!)
// Writes:
//   cover_tex.rgb = mix(backbuf, matched_hudless, cover)  (bit-exact backbuf on 95% world, clean hudless behind 5% HUD!)
//   cover_tex.a   = cover (0 = pure 3D world, 1 = HUD element)
// ============================================================================
kernel void fw_hud_cover(
    texture2d<float, access::read>  shown_tex [[texture(0)]],
    texture2d<float, access::read>  scene_tex [[texture(1)]],
    texture2d<float, access::write> cover_tex [[texture(2)]],
    constant WarpParams&            params    [[buffer(0)]],
    uint2                           gid       [[thread_position_in_grid]])
{
    if (gid.x >= cover_tex.get_width() || gid.y >= cover_tex.get_height()) return;
    float3 sb = max(shown_tex.read(gid).rgb, 0.0f);

    if (params.hud_mode == 4u) {
        // Exact Separate UI Mask mode (Cyberpunk 3456x2160 RGBA8Unorm_sRGB UI render target!):
        // - 100.00% of 3D world pixels have ui == (0,0,0,0) -> ZERO world ghosting, ZERO HDR exposure drift!
        // - 2px dilation catches anti-aliased HUD text fringes; 7-step spiral up to 280px cleanly erases even
        //   the 350x350 minimap & objective boxes from the warp source so ZERO HUD pixels can ghost/slide!
        int w = int(params.size.x);
        int h = int(params.size.y);
        auto ui_alpha_at = [&](int2 p) -> float {
            float4 u = scene_tex.read(uint2(clamp(p, int2(0), int2(w - 1, h - 1))));
            return saturate(max(u.a, max(u.r, max(u.g, u.b))));
        };
        int2 ig = int2(gid);
        float a = ui_alpha_at(ig);
        // 6px halo dilation for erasing anti-aliased HUD + additive glow halos (e.g. orange waypoint glow)
        // from the warped background layer, while keeping the final pinning mask (.a) strictly crisp!
        float a_dil = max(a, max(
            max(ui_alpha_at(ig + int2( 2, 0)), ui_alpha_at(ig + int2(-2, 0))),
            max(ui_alpha_at(ig + int2( 0, 2)), ui_alpha_at(ig + int2( 0,-2)))));
        a_dil = max(a_dil, max(
            max(ui_alpha_at(ig + int2( 6, 0)), ui_alpha_at(ig + int2(-6, 0))),
            max(ui_alpha_at(ig + int2( 0, 6)), ui_alpha_at(ig + int2( 0,-6)))));
        a_dil = max(a_dil, max(
            max(ui_alpha_at(ig + int2( 4, 4)), ui_alpha_at(ig + int2(-4, 4))),
            max(ui_alpha_at(ig + int2( 4,-4)), ui_alpha_at(ig + int2(-4,-4)))));
        if (a_dil <= 0.004f) {
            cover_tex.write(float4(sb, 0.0f), gid);
            return;
        }
        float3 fill_sum = float3(0.0f);
        float  fill_w   = 0.0f;
        const int radii[7] = {8, 16, 32, 64, 120, 196, 280};
        for (int ri = 0; ri < 7 && fill_w < 1.5f; ++ri) {
            int rad = radii[ri];
            for (int d = 0; d < 8; ++d) {
                int2 q = clamp(ig + kSearchDirs[d] * rad, int2(0), int2(w - 1, h - 1));
                if (ui_alpha_at(q) <= 0.004f &&
                    ui_alpha_at(q + int2(4, 0)) <= 0.008f && ui_alpha_at(q + int2(-4, 0)) <= 0.008f &&
                    ui_alpha_at(q + int2(0, 4)) <= 0.008f && ui_alpha_at(q + int2(0, -4)) <= 0.008f) {
                    fill_sum += max(shown_tex.read(uint2(q)).rgb, 0.0f);
                    fill_w   += 1.0f;
                }
            }
        }
        float3 cleaned = (fill_w > 0.5f) ? (fill_sum / fill_w) : sb;
        // Store dilated alpha in .a only where true UI exists (keeps pin crisp while erasing 2px halo!)
        cover_tex.write(float4(cleaned, a), gid);
        return;
    }

    float3 sh = max(scene_tex.read(gid).rgb, 0.0f);
    float  a  = 0.0f;
    float3 h_matched = sh;

    if (params.hud_pq_scale > 0.0f) {
        // HDR10 ST.2084 PQ Rec.2020 mode: convert Linear Rec.709 hudless into exact PQ Rec.2020 space!
        h_matched = rec709_to_pq2020(sh, params.hud_pq_scale);
        float3 apart = abs(sb - h_matched);
        float  gap   = max(apart.r, max(apart.g, apart.b));
        // World residual in PQ space is ~0.009 (max ~0.024); HUD elements sit at 0.08..0.85!
        a = smoothstep(0.055f, 0.13f, gap);
    } else {
        // SDR / matched colorspace mode
        float3 b      = sb / (1.0f + sb);
        float3 h      = sh / (1.0f + sh);
        float3 lit    = (b - h) / max(1.0f - h, 1.0f / 255.0f);
        float3 dimmed = (h - b) / max(h, 1.0f / 255.0f);
        float3 each   = max(lit, dimmed);
        float3 apart  = abs(b - h);
        float  gap    = max(apart.r, max(apart.g, apart.b));
        a = saturate(max(each.r, max(each.g, each.b))) * smoothstep(6.0f / 255.0f, 16.0f / 255.0f, gap);
    }
    // Synthesize cleaned warp source: bit-exact backbuf where world, PQ-matched hudless where HUD!
    float3 cleaned = mix(sb, h_matched, a);
    cover_tex.write(float4(cleaned, a), gid);
}

// ============================================================================
// Pass 6: Final Composite (Viewmodel Restoration + HUD Preservation)
// ============================================================================
kernel void fw_composite_final(
    texture2d<float, access::read>   warped_tex     [[texture(0)]],
    texture2d<float, access::read>   orig_colour    [[texture(1)]],
    texture2d<float, access::sample> mask_tex       [[texture(2)]],
    texture2d<float, access::read>   ui_or_backbuf  [[texture(3)]],
    texture2d<float, access::read>   cover_tex      [[texture(4)]],
    texture2d<float, access::write>  final_tex      [[texture(5)]],
    constant WarpParams&             params         [[buffer(0)]],
    uint2                            gid            [[thread_position_in_grid]])
{
    if (gid.x >= params.size.x || gid.y >= params.size.y) return;

    float4 warped = warped_tex.read(gid);
    float3 rgb    = warped.rgb;

    // Restore unwarped first-person viewmodel (hands/weapon) if enabled
    if (params.has_viewmodel != 0u) {
        constexpr sampler nst(coord::normalized, address::clamp_to_edge, filter::nearest);
        float2 uv = (float2(gid) + 0.5f) / float2(params.size);
        if (mask_tex.sample(nst, uv).r > 0.5f) {
            rgb = orig_colour.read(gid).rgb;
        }
    }

    // Apply unwarped HUD
    if (params.hud_mode == 1u) {
        // Straight-alpha separate UI texture (e.g. MetalFX uiTexture with isUITextureComposited = NO)
        float4 ui = ui_or_backbuf.read(gid);
        rgb = mix(rgb, ui.rgb, saturate(ui.a));
    } else if (params.hud_mode == 2u) {
        // Premultiplied-alpha separate UI texture
        float4 ui = ui_or_backbuf.read(gid);
        rgb = saturate(ui.rgb + rgb * (1.0f - saturate(ui.a)));
    } else if (params.hud_mode == 3u) {
        // Composited backbuffer + PQ/SDR-matched hudless cover:
        // Since Pass 3 warped cleaned backbuf (bit-exact world + hudless behind HUD),
        // we simply pin the crisp unwarped HUD directly over pixels where cover > 0!
        float3 with_hud = ui_or_backbuf.read(gid).rgb;
        float  cover    = cover_tex.read(gid).a;
        if (params.debug_black != 0u || params.hud_pq_scale > 0.0f) {
            rgb = mix(rgb, with_hud, cover);
        } else {
            float3 without_hud = orig_colour.read(gid).rgb;
            float3 hud_comp = max(with_hud + (1.0f - cover) * (rgb - without_hud), 0.0f);
            float  hud_mask = smoothstep(0.0f, 0.06f, cover);
            rgb = mix(rgb, hud_comp, hud_mask);
        }
    } else if (params.hud_mode == 4u) {
        // Exact Separate UI Mask mode: pin exact HDR10 PQ backbuf HUD using exact UI render-target mask!
        // Crisp smoothstep(0.015, 0.20) pins both text and semi-transparent HUD boxes without inner double-ghosting!
        float3 with_hud = ui_or_backbuf.read(gid).rgb;
        float  cover    = cover_tex.read(gid).a;
        float  pin      = smoothstep(0.015f, 0.20f, cover);
        rgb = mix(rgb, with_hud, pin);
    }

    final_tex.write(float4(rgb, 1.0f), gid);
}

// ============================================================================
// Pass 7: Zero-Window GPU Bitmap-Font OSD (draws directly onto Metal drawable,
//         eliminating AppKit NSWindow/NSPanel interference with Cmd+Tab & Spaces!)
// ============================================================================
struct OsdParams {
    uint2 origin;
    uint  scale;
    uint  num_chars;
    uint  chars[96]; // Packed ASCII bytes (one char per uint for simple alignment)
};

inline uint glyph_row_5x7(uint ch, uint row) {
    // 5-bit row bitmasks (MSB = left pixel, bit 4..0) for uppercase ASCII + digits + punctuation
    switch (ch) {
        case '0': { const uint g[7] = {14,17,19,21,25,17,14}; return g[row]; }
        case '1': { const uint g[7] = { 4,12, 4, 4, 4, 4,14}; return g[row]; }
        case '2': { const uint g[7] = {14,17, 1, 6, 8,16,31}; return g[row]; }
        case '3': { const uint g[7] = {30, 1, 1,14, 1, 1,30}; return g[row]; }
        case '4': { const uint g[7] = { 2, 6,10,18,31, 2, 2}; return g[row]; }
        case '5': { const uint g[7] = {31,16,30, 1, 1,17,14}; return g[row]; }
        case '6': { const uint g[7] = {14,16,30,17,17,17,14}; return g[row]; }
        case '7': { const uint g[7] = {31, 1, 2, 4, 8, 8, 8}; return g[row]; }
        case '8': { const uint g[7] = {14,17,17,14,17,17,14}; return g[row]; }
        case '9': { const uint g[7] = {14,17,17,15, 1, 1,14}; return g[row]; }
        case 'A': { const uint g[7] = {14,17,17,31,17,17,17}; return g[row]; }
        case 'B': { const uint g[7] = {30,17,17,30,17,17,30}; return g[row]; }
        case 'C': { const uint g[7] = {14,17,16,16,16,17,14}; return g[row]; }
        case 'D': { const uint g[7] = {30,17,17,17,17,17,30}; return g[row]; }
        case 'E': { const uint g[7] = {31,16,16,30,16,16,31}; return g[row]; }
        case 'F': { const uint g[7] = {31,16,16,30,16,16,16}; return g[row]; }
        case 'G': { const uint g[7] = {14,17,16,23,17,17,14}; return g[row]; }
        case 'H': { const uint g[7] = {17,17,17,31,17,17,17}; return g[row]; }
        case 'I': { const uint g[7] = {14, 4, 4, 4, 4, 4,14}; return g[row]; }
        case 'J': { const uint g[7] = { 7, 2, 2, 2, 2,18,12}; return g[row]; }
        case 'K': { const uint g[7] = {17,18,20,24,20,18,17}; return g[row]; }
        case 'L': { const uint g[7] = {16,16,16,16,16,16,31}; return g[row]; }
        case 'M': { const uint g[7] = {17,27,21,21,17,17,17}; return g[row]; }
        case 'N': { const uint g[7] = {17,25,21,19,17,17,17}; return g[row]; }
        case 'O': { const uint g[7] = {14,17,17,17,17,17,14}; return g[row]; }
        case 'P': { const uint g[7] = {30,17,17,30,16,16,16}; return g[row]; }
        case 'Q': { const uint g[7] = {14,17,17,17,21,18,13}; return g[row]; }
        case 'R': { const uint g[7] = {30,17,17,30,20,18,17}; return g[row]; }
        case 'S': { const uint g[7] = {15,16,16,14, 1, 1,30}; return g[row]; }
        case 'T': { const uint g[7] = {31, 4, 4, 4, 4, 4, 4}; return g[row]; }
        case 'U': { const uint g[7] = {17,17,17,17,17,17,14}; return g[row]; }
        case 'V': { const uint g[7] = {17,17,17,17,17,10, 4}; return g[row]; }
        case 'W': { const uint g[7] = {17,17,17,21,21,27,17}; return g[row]; }
        case 'X': { const uint g[7] = {17,17,10, 4,10,17,17}; return g[row]; }
        case 'Y': { const uint g[7] = {17,17,10, 4, 4, 4, 4}; return g[row]; }
        case 'Z': { const uint g[7] = {31, 1, 2, 4, 8,16,31}; return g[row]; }
        case '.': { const uint g[7] = { 0, 0, 0, 0, 0,12,12}; return g[row]; }
        case ':': { const uint g[7] = { 0,12,12, 0,12,12, 0}; return g[row]; }
        case '/': { const uint g[7] = { 1, 2, 2, 4, 8, 8,16}; return g[row]; }
        case '-': { const uint g[7] = { 0, 0, 0,31, 0, 0, 0}; return g[row]; }
        case '+': { const uint g[7] = { 0, 4, 4,31, 4, 4, 0}; return g[row]; }
        case '|': { const uint g[7] = { 4, 4, 4, 4, 4, 4, 4}; return g[row]; }
        case '>': { const uint g[7] = {16, 8, 4, 2, 4, 8,16}; return g[row]; }
        default:  return 0u;
    }
}

kernel void fw_draw_osd(
    texture2d<float, access::write> target [[texture(0)]],
    constant OsdParams&             osd    [[buffer(0)]],
    uint2                           gid    [[thread_position_in_grid]])
{
    uint pad   = 6u * osd.scale;
    uint cw    = 6u * osd.scale;
    uint ch    = 7u * osd.scale;
    uint box_w = osd.num_chars * cw + pad * 2u;
    uint box_h = ch + pad * 2u;
    if (gid.x >= box_w || gid.y >= box_h) return;

    uint2 px = osd.origin + gid;
    if (px.x >= target.get_width() || px.y >= target.get_height()) return;

    // Crisp opaque dark-navy pill (write-only: works on 100% of writable Metal formats!)
    float3 col = float3(0.015f, 0.025f, 0.045f);
    if (gid.x == 0u || gid.y == 0u || gid.x == box_w - 1u || gid.y == box_h - 1u) {
        col = float3(0.08f, 0.45f, 0.55f);
    }

    if (gid.x >= pad && gid.y >= pad && gid.x < box_w - pad && gid.y < box_h - pad) {
        uint lx = gid.x - pad;
        uint ly = gid.y - pad;
        uint ci = lx / cw;
        uint gx = (lx % cw) / osd.scale;
        uint gy = ly / osd.scale;
        if (ci < osd.num_chars && gx < 5u && gy < 7u) {
            uint bits = glyph_row_5x7(osd.chars[ci], gy);
            if (((bits >> (4u - gx)) & 1u) != 0u) {
                col = float3(0.15f, 0.92f, 0.95f);
            }
        }
    }
    target.write(float4(col, 1.0f), px);
}

// ============================================================================
// Pass 8: Zero-Stutter 90 FPS Diagnostic Burst Snapshot (PRE-WARP | POST-WARP)
//         Downsamples into 1280x400 RGBA8 shared texture with HDR10 PQ -> sRGB tone-map!
// ============================================================================
inline float3 pq_to_linear_nits(float3 pq) {
    float3 p = clamp(pq, 0.0f, 1.0f);
    constexpr float m1 = 0.1593017578125f;
    constexpr float m2 = 78.84375f;
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    float3 pm = pow(p, float3(1.0f / m2));
    float3 num = max(pm - c1, 0.0f);
    float3 den = max(c2 - c3 * pm, 1e-6f);
    return pow(num / den, float3(1.0f / m1)) * 10000.0f;
}

inline float3 rec2020_to_rec709(float3 c) {
    return float3(
         1.6604910f * c.r - 0.5876411f * c.g - 0.0728499f * c.b,
        -0.1245505f * c.r + 1.1328999f * c.g - 0.0083494f * c.b,
        -0.0181508f * c.r - 0.1005789f * c.g + 1.1187297f * c.b);
}

inline float3 tonemap_hdr10_to_srgb(float3 pq_rgb) {
    float3 nits2020 = pq_to_linear_nits(pq_rgb);
    float3 lin709   = max(rec2020_to_rec709(nits2020) / 220.0f, 0.0f);
    // Filmic Reinhard roll-off so highlights don't blow out and shadows remain legible
    float3 mapped   = (lin709 * (1.0f + lin709 * 0.25f)) / (1.0f + lin709);
    return pow(clamp(mapped, 0.0f, 1.0f), float3(1.0f / 2.2f));
}

struct SnapParams {
    uint2 out_size;
    uint  is_hdr;
    uint  _pad;
};

kernel void fw_snap_sidebyside(
    texture2d<float, access::sample> pre_tex  [[texture(0)]],
    texture2d<float, access::sample> post_tex [[texture(1)]],
    texture2d<float, access::write>  out_tex  [[texture(2)]],
    constant SnapParams&             sp       [[buffer(0)]],
    uint2                            gid      [[thread_position_in_grid]])
{
    if (gid.x >= sp.out_size.x || gid.y >= sp.out_size.y) return;
    uint half_w = sp.out_size.x / 2u;
    if (gid.x == half_w - 1u || gid.x == half_w) {
        out_tex.write(float4(0.10f, 0.90f, 0.95f, 1.0f), gid);
        return;
    }

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    bool is_right = (gid.x >= half_w);
    float2 uv = float2((float(is_right ? (gid.x - half_w) : gid.x) + 0.5f) / float(half_w),
                       (float(gid.y) + 0.5f) / float(sp.out_size.y));

    float3 rgb = is_right ? post_tex.sample(lin, uv).rgb : pre_tex.sample(lin, uv).rgb;
    if (sp.is_hdr != 0u) {
        rgb = tonemap_hdr10_to_srgb(rgb);
    } else {
        rgb = clamp(rgb, 0.0f, 1.0f);
    }
    out_tex.write(float4(rgb, 1.0f), gid);
}

// ============================================================================
// Pass 9: 3-microsecond GPU MetalFX FrameInterpolator Fallback Detector
//         Measures mean |interp_tex - real_tex| across an 8x8 central grid.
//         When MetalFX optical flow aborts on fast pans (>9 deg/frame) and
//         copies real(N) into outputTexture, out_diff[0] drops to ~0.000!
// ============================================================================
kernel void fw_detect_fi_dup(
    texture2d<float, access::sample> interp_tex [[texture(0)]],
    texture2d<float, access::sample> real_tex   [[texture(1)]],
    device float*                    out_diff   [[buffer(0)]],
    uint2                            tid        [[thread_position_in_threadgroup]])
{
    threadgroup float acc[64];
    uint idx = tid.y * 8u + tid.x;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = float2(0.15f + 0.70f * ((float(tid.x) + 0.5f) / 8.0f),
                       0.15f + 0.70f * ((float(tid.y) + 0.5f) / 8.0f));
    float3 a = interp_tex.sample(lin, uv).rgb;
    float3 b = real_tex.sample(lin, uv).rgb;
    // Relative difference handles both linear HDR (>1.0) and SDR (0..1) cleanly!
    float3 d = abs(a - b) / (max(max(a, b), float3(0.05f)));
    acc[idx] = (d.r + d.g + d.b) * (1.0f / 3.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (idx == 0u) {
        float sum = 0.0f;
        for (uint i = 0u; i < 64u; ++i) sum += acc[i];
        out_diff[0] = sum * (1.0f / 64.0f);
    }
}
