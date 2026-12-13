#include <metal_stdlib>
using namespace metal;

// ============================================================================
// MetalWarpLab — Standalone 3D Cyberpunk-Inspired Test Scene
// Renders:
//   - Neon architectural city blocks, moving pillars, ground grid (with reversed-Z depth)
//   - First-person viewmodel (weapon silhouette at z < 0.75m for NoWarpMask testing)
//   - Crisp separate UI/HUD layer (crosshair, minimap frame, bars) for HUD preservation testing
//   - Fullscreen blit pass for displaying final warped texture to CAMetalLayer
// ============================================================================

struct SceneUniforms {
    float4x4 view_proj;
    float4x4 model;
    float4   color_tint;
    float    time_sec;
    float    is_viewmodel;
    float    _pad0;
    float    _pad1;
};

struct VertexIn {
    float3 pos    [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 uv     [[attribute(2)]];
};

struct VertexOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_norm;
    float2 uv;
    float4 tint;
    float  is_vm;
};

vertex VertexOut lab_scene_vs(
    const device float*  verts    [[buffer(0)]],
    constant SceneUniforms& u     [[buffer(1)]],
    uint                 vid      [[vertex_id]])
{
    // Interleaved vertex format: pos(3), normal(3), uv(2) = 8 floats
    uint base = vid * 8u;
    float3 pos  = float3(verts[base + 0], verts[base + 1], verts[base + 2]);
    float3 norm = float3(verts[base + 3], verts[base + 4], verts[base + 5]);
    float2 uv   = float2(verts[base + 6], verts[base + 7]);

    float4 wp = u.model * float4(pos, 1.0f);
    VertexOut out;
    out.position   = u.view_proj * wp;
    out.world_pos  = wp.xyz;
    out.world_norm = normalize((u.model * float4(norm, 0.0f)).xyz);
    out.uv         = uv;
    out.tint       = u.color_tint;
    out.is_vm      = u.is_viewmodel;
    return out;
}

fragment float4 lab_scene_fs(VertexOut in [[stage_in]]) {
    // High-contrast cyberpunk neon grid + crisp architectural lines (ideal for judging warp & edge artifacts!)
    float3 L1 = normalize(float3(0.4f, 0.8f, 0.3f));
    float3 L2 = normalize(float3(-0.6f, 0.3f, -0.7f));
    float3 N  = normalize(in.world_norm);

    float ndl1 = max(dot(N, L1), 0.0f);
    float ndl2 = max(dot(N, L2), 0.0f);

    float3 base = in.tint.rgb;
    if (in.is_vm < 0.5f) {
        // Architectural window/grid pattern
        float2 g = abs(fract(in.uv * 4.0f - 0.5f) - 0.5f) / fwidth(in.uv * 4.0f);
        float line = 1.0f - min(min(g.x, g.y), 1.0f);
        float3 neon = mix(float3(0.05f, 0.95f, 1.0f), float3(1.0f, 0.15f, 0.55f),
                          saturate(in.world_pos.y * 0.06f));
        base = mix(base, neon, line * 0.65f);
    }

    float3 lit = base * (0.22f + 0.70f * ndl1) + float3(0.15f, 0.55f, 0.9f) * (0.35f * ndl2);
    return float4(saturate(lit), 1.0f);
}

// ============================================================================
// Procedural HUD Pass (written to separate uiTexture — crisp crosshair, minimap, reticle)
// ============================================================================
struct HudUniforms {
    uint2 size;
    float warp_enabled;
    float time_sec;
    float base_fps;
    float shown_fps;
    float game_lat_ms;
    float warp_lat_ms;
};

kernel void lab_draw_hud(
    texture2d<float, access::write> ui_tex [[texture(0)]],
    constant HudUniforms&           u      [[buffer(0)]],
    uint2                           gid    [[thread_position_in_grid]])
{
    if (gid.x >= u.size.x || gid.y >= u.size.y) return;

    float2 p = float2(gid);
    float2 c = float2(u.size) * 0.5f;
    float4 col = float4(0.0f);

    // 1. Center Cyberpunk-style cyan crosshair (must NEVER shift or blur during Frame Warp!)
    float2 d = abs(p - c);
    bool ch_h = (d.y < 1.5f) && (d.x >= 5.0f && d.x <= 18.0f);
    bool ch_v = (d.x < 1.5f) && (d.y >= 5.0f && d.y <= 18.0f);
    bool ch_dot = (length(p - c) < 2.0f);
    if (ch_h || ch_v || ch_dot) {
        col = float4(0.05f, 0.95f, 1.0f, 0.95f);
    }

    // 2. Top-right minimap box (cyberpunk red/cyan HUD frame)
    float2 mm_min = float2(float(u.size.x) - 240.0f, 24.0f);
    float2 mm_max = float2(float(u.size.x) - 24.0f, 200.0f);
    if (p.x >= mm_min.x && p.x <= mm_max.x && p.y >= mm_min.y && p.y <= mm_max.y) {
        bool border = (p.x - mm_min.x < 2.5f) || (mm_max.x - p.x < 2.5f) ||
                      (p.y - mm_min.y < 2.5f) || (mm_max.y - p.y < 2.5f);
        if (border) {
            col = float4(0.95f, 0.22f, 0.32f, 0.92f);
        } else {
            // Subtle translucent minimap grid
            float2 rel = p - mm_min;
            bool grid = (fmod(rel.x, 24.0f) < 1.0f) || (fmod(rel.y, 24.0f) < 1.0f);
            col = grid ? float4(0.95f, 0.22f, 0.32f, 0.35f) : float4(0.04f, 0.06f, 0.10f, 0.48f);
        }
    }

    // 3. Bottom-left health/stamina bars + Frame Warp status indicator
    float2 bar_min = float2(28.0f, float(u.size.y) - 64.0f);
    float2 bar_max = float2(290.0f, float(u.size.y) - 46.0f);
    if (p.x >= bar_min.x && p.x <= bar_max.x && p.y >= bar_min.y && p.y <= bar_max.y) {
        bool border = (p.x - bar_min.x < 2.0f) || (bar_max.x - p.x < 2.0f) ||
                      (p.y - bar_min.y < 2.0f) || (bar_max.y - p.y < 2.0f);
        if (border) {
            col = float4(1.0f, 0.30f, 0.35f, 0.9f);
        } else if (p.x < bar_min.x + 210.0f) {
            col = float4(0.95f, 0.20f, 0.28f, 0.80f);
        } else {
            col = float4(0.10f, 0.05f, 0.08f, 0.50f);
        }
    }

    // Status pill (top-left): green = Warp ON, amber = Warp OFF
    float2 pill_min = float2(24.0f, 24.0f);
    float2 pill_max = float2(42.0f, 42.0f);
    if (p.x >= pill_min.x && p.x <= pill_max.x && p.y >= pill_min.y && p.y <= pill_max.y) {
        col = (u.warp_enabled > 0.5f) ? float4(0.15f, 0.95f, 0.45f, 0.95f)
                                      : float4(0.95f, 0.65f, 0.10f, 0.95f);
    }

    ui_tex.write(col, gid);
}

// ============================================================================
// Fullscreen Blit Pass (Displays a texture onto CAMetalLayer drawable)
// ============================================================================
struct BlitOut {
    float4 pos [[position]];
    float2 uv;
};

vertex BlitOut lab_blit_vs(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    float2 uv[3]  = { float2(0.0f, 1.0f),   float2(2.0f, 1.0f),  float2(0.0f, -1.0f) };
    BlitOut o;
    o.pos = float4(pos[vid], 0.0f, 1.0f);
    o.uv  = uv[vid];
    return o;
}

fragment float4 lab_blit_fs(BlitOut in [[stage_in]],
                            texture2d<float, access::sample> tex [[texture(0)]])
{
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    return tex.sample(s, in.uv);
}
