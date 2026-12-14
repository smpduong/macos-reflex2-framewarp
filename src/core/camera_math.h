#pragma once
// Core camera, quaternion, matrix, and third-person orbit math for macOS Frame Warp.
// Uses simd::float4x4 (column-major, column vectors: clip = VP * worldPos) for Metal GPU upload,
// and double precision for CPU camera tracking, interpolation, and draw-ahead prediction.

#include <simd/simd.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace fw {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(Vec3 v) { return std::sqrt(dot(v, v)); }

inline Vec3 normalize(Vec3 v) {
    double len = norm(v);
    if (len < 1e-12) return {0.0, 0.0, 0.0};
    return {v.x / len, v.y / len, v.z / len};
}

inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Camera orthonormal basis in world space.
// Note: Supports both Z-up (REDengine / Cyberpunk 2077) and Y-up (MetalWarpLab).
struct Axes {
    Vec3 right = {1, 0, 0};
    Vec3 up    = {0, 1, 0};
    Vec3 fwd   = {0, 0, -1};
};

// Rotate camera basis by yaw (about world_up) and pitch (about camera right).
inline Axes turned_about_up(const Axes& a, double yaw_rad, double pitch_rad, Vec3 world_up) {
    // Rodrigues rotation around world_up
    auto rot_axis = [](Vec3 v, Vec3 k, double angle) -> Vec3 {
        double c = std::cos(angle);
        double s = std::sin(angle);
        double kv = dot(k, v);
        Vec3 kxv = cross(k, v);
        return v * c + kxv * s + k * (kv * (1.0 - c));
    };

    Vec3 right = normalize(rot_axis(a.right, world_up, yaw_rad));
    Vec3 up    = normalize(rot_axis(a.up,    world_up, yaw_rad));
    Vec3 fwd   = normalize(rot_axis(a.fwd,   world_up, yaw_rad));

    double cp = std::cos(pitch_rad), sp = std::sin(pitch_rad);
    Vec3 new_up  = normalize(up * cp - fwd * sp);
    Vec3 new_fwd = normalize(fwd * cp + up * sp);
    return {right, new_up, new_fwd};
}

// Smoothly interpolate between two nearby camera orientations (used for Frame Gen warped pictures).
inline Axes partway(const Axes& a, const Axes& b, double part) {
    double rest = 1.0 - part;
    auto less = [](Vec3 v, Vec3 along) { return v - along * dot(v, along); };
    Axes mid;
    mid.fwd   = normalize(a.fwd * rest + b.fwd * part);
    mid.right = normalize(less(a.right * rest + b.right * part, mid.fwd));
    mid.up    = normalize(less(less(a.up * rest + b.up * part, mid.fwd), mid.right));
    return mid;
}

// Quaternion (x, y, z, w) -> Z-up REDengine Axes (X=right, Y=forward, Z=up).
inline void quat_rotate(const double q[4], const double v[3], double out[3]) {
    const double t[3] = {
        2.0 * (q[1] * v[2] - q[2] * v[1]),
        2.0 * (q[2] * v[0] - q[0] * v[2]),
        2.0 * (q[0] * v[1] - q[1] * v[0])
    };
    out[0] = v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]);
    out[1] = v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]);
    out[2] = v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]);
}

inline Axes axes_from_redengine_quat(const double q[4]) {
    const double x[3] = {1, 0, 0}, y[3] = {0, 1, 0}, z[3] = {0, 0, 1};
    double r[3], f[3], u[3];
    quat_rotate(q, x, r);
    quat_rotate(q, y, f);
    quat_rotate(q, z, u);
    return {{r[0], r[1], r[2]}, {u[0], u[1], u[2]}, {f[0], f[1], f[2]}};
}

inline void quat_mul(const double a[4], const double b[4], double out[4]) {
    out[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    out[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    out[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    out[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}

// Column-major World-to-View matrix (right-handed camera looking down -Z in view space, standard Metal/OpenGL)
inline simd::float4x4 make_world_to_view_rh(const Axes& a, Vec3 eye) {
    // View space: +X = right, +Y = up, -Z = fwd  => z_view = -dot(p - eye, fwd)
    Vec3 z_axis = a.fwd * -1.0;
    simd::float4 c0 = {float(a.right.x), float(a.up.x), float(z_axis.x), 0.0f};
    simd::float4 c1 = {float(a.right.y), float(a.up.y), float(z_axis.y), 0.0f};
    simd::float4 c2 = {float(a.right.z), float(a.up.z), float(z_axis.z), 0.0f};
    simd::float4 c3 = {
        float(-dot(eye, a.right)),
        float(-dot(eye, a.up)),
        float(-dot(eye, z_axis)),
        1.0f
    };
    return simd::float4x4(c0, c1, c2, c3);
}

// Column-major Perspective View-to-Clip matrix (Metal Z in [0, 1], right-handed camera looking down -Z).
// Supports reversed-Z (near -> 1, far -> 0) and standard-Z (near -> 0, far -> 1).
inline simd::float4x4 make_perspective_rh(float fov_y_rad, float aspect, float near_z, float far_z, bool reversed_z) {
    float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    simd::float4x4 m = {0};
    m.columns[0][0] = f / aspect;
    m.columns[1][1] = f;
    m.columns[2][3] = -1.0f;
    if (reversed_z) {
        // Infinite or finite reversed-Z: z_ndc = (n*f / (f-n)) / (-z_v) - n/(f-n)
        float inv = 1.0f / (far_z - near_z);
        m.columns[2][2] = near_z * inv;
        m.columns[3][2] = (far_z * near_z) * inv;
    } else {
        float inv = 1.0f / (near_z - far_z);
        m.columns[2][2] = far_z * inv;
        m.columns[3][2] = (far_z * near_z) * inv;
    }
    return m;
}

// Re-scales an existing projection matrix to a wider FOV (for Advanced "Zoom out" debug view).
inline simd::float4x4 zoom_out_projection(simd::float4x4 proj, float extra_fov_deg) {
    if (extra_fov_deg <= 0.01f) return proj;
    float fy = std::abs(proj.columns[1][1]);
    if (fy < 1e-4f) return proj;
    float base_fov = 2.0f * std::atan(1.0f / fy);
    float new_fov  = std::min(base_fov + extra_fov_deg * (3.14159265f / 180.0f), 2.85f);
    float scale    = std::tan(base_fov * 0.5f) / std::tan(new_fov * 0.5f);
    proj.columns[0][0] *= scale;
    proj.columns[1][1] *= scale;
    return proj;
}

// GPU-resident 192-byte matrix block read directly by framewarp.metal
struct WarpMatricesGPU {
    simd::float4x4 to_drawn;    // VP_rendered * inv(VP_target)  : target_clip -> rendered_clip
    simd::float4x4 from_drawn;  // VP_target   * inv(VP_rendered): rendered_clip -> target_clip
    simd::float4x4 to_prev;     // VP_prev     * inv(VP_target)  : target_clip -> prev_clip
};

inline void build_warp_matrices(
    WarpMatricesGPU& out,
    const simd::float4x4& target_w2v,
    const simd::float4x4& target_v2c,
    const simd::float4x4& rendered_w2v,
    const simd::float4x4& rendered_v2c,
    const simd::float4x4* prev_w2v = nullptr,
    const simd::float4x4* prev_v2c = nullptr)
{
    simd::float4x4 vp_target   = simd_mul(target_v2c, target_w2v);
    simd::float4x4 vp_rendered = simd_mul(rendered_v2c, rendered_w2v);
    simd::float4x4 inv_target  = simd_inverse(vp_target);
    simd::float4x4 inv_rend    = simd_inverse(vp_rendered);

    out.to_drawn   = simd_mul(vp_rendered, inv_target);
    out.from_drawn = simd_mul(vp_target, inv_rend);

    if (prev_w2v && prev_v2c) {
        simd::float4x4 vp_prev = simd_mul(*prev_v2c, *prev_w2v);
        out.to_prev = simd_mul(vp_prev, inv_target);
    } else {
        out.to_prev = matrix_identity_float4x4;
    }
}

// Apply a relative camera-space yaw/pitch rotation to an arbitrary MetalFX WorldToView matrix!
// Convention: R = Rx(pitch) * Ry(yaw) applied on the left: target_w2v = R * rendered_w2v.
// Matching extraction: given R_rel = curr_w2v * inv(prev_w2v),
//   yaw   = atan2(R_rel.columns[2][0], R_rel.columns[0][0])
//   pitch = atan2(R_rel.columns[1][2], R_rel.columns[1][1])
// Because extraction and application use the exact same algebraic basis, sign & handedness
// auto-calibrate cleanly for any game (Z-up/Y-up, LH/RH)!
inline simd::float4x4 rotate_view_matrix(
    const simd::float4x4& w2v,
    float yaw_rad,
    float pitch_rad,
    bool right_handed = true)
{
    float sy = std::sin(yaw_rad),   cy = std::cos(yaw_rad);
    float sp = std::sin(pitch_rad), cp = std::cos(pitch_rad);
    float sign = right_handed ? 1.0f : -1.0f;

    // Rotation around Y (yaw) in view space
    simd::float4x4 Ry = matrix_identity_float4x4;
    Ry.columns[0][0] =  cy;
    Ry.columns[0][2] = -sy * sign;
    Ry.columns[2][0] =  sy * sign;
    Ry.columns[2][2] =  cy;

    // Rotation around X (pitch) in view space
    simd::float4x4 Rx = matrix_identity_float4x4;
    Rx.columns[1][1] =  cp;
    Rx.columns[1][2] =  sp * sign;
    Rx.columns[2][1] = -sp * sign;
    Rx.columns[2][2] =  cp;

    // Apply yaw then pitch to the camera's view coordinates: R = Rx * Ry
    simd::float4x4 R = simd_mul(Rx, Ry);
    return simd_mul(R, w2v);
}

// Extract exact view-space (yaw_rad, pitch_rad) between prev_w2v and curr_w2v in the
// exact same basis used by rotate_view_matrix(..., right_handed=true).
inline void extract_view_rotation_delta(
    const simd::float4x4& prev_w2v,
    const simd::float4x4& curr_w2v,
    double& out_yaw_rad,
    double& out_pitch_rad)
{
    simd::float4x4 rel = simd_mul(curr_w2v, simd_inverse(prev_w2v));
    out_yaw_rad   = std::atan2(double(rel.columns[2][0]), double(rel.columns[0][0]));
    out_pitch_rad = std::atan2(double(rel.columns[1][2]), double(rel.columns[1][1]));
}

// Pure 3x3 LH world-to-view rotation matrix from REDengine Z-up Axes (matches Cyberpunk w2v basis exactly!).
inline simd::float4x4 make_rot_w2v_lh(const Axes& a) {
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = {float(a.right.x), float(a.up.x), float(a.fwd.x), 0.0f};
    m.columns[1] = {float(a.right.y), float(a.up.y), float(a.fwd.y), 0.0f};
    m.columns[2] = {float(a.right.z), float(a.up.z), float(a.fwd.z), 0.0f};
    return m;
}

// Extract REDengine Z-up world camera Axes from Cyberpunk's LH worldToViewMatrix (rows 0, 1, 2).
inline Axes axes_from_w2v_lh(const simd::float4x4& w2v) {
    Axes a;
    a.right = normalize({double(w2v.columns[0][0]), double(w2v.columns[1][0]), double(w2v.columns[2][0])});
    a.up    = normalize({double(w2v.columns[0][1]), double(w2v.columns[1][1]), double(w2v.columns[2][1])});
    a.fwd   = normalize({double(w2v.columns[0][2]), double(w2v.columns[1][2]), double(w2v.columns[2][2])});
    return a;
}

// Exact world-space Z-up Euler (yaw, pitch) from camera Axes:
//   - yaw   is pure rotation around world +Z (0 when fwd=+Y, +pi/2 when fwd=-X) — ZERO cos(pitch) shrink!
//   - pitch is exact elevation asin(fwd.z) in [-pi/2, +pi/2] — ZERO spherical holonomy drift!
inline void extract_world_zup_angles(const Axes& a, double& out_yaw_rad, double& out_pitch_rad) {
    out_pitch_rad = std::asin(std::clamp(a.fwd.z, -1.0, 1.0));
    double horiz  = std::hypot(a.fwd.x, a.fwd.y);
    if (horiz > 0.15) {
        out_yaw_rad = std::atan2(-a.fwd.x, a.fwd.y);
    } else {
        out_yaw_rad = std::atan2(a.right.y, a.right.x);
    }
}

inline void extract_world_zup_angles(const simd::float4x4& w2v, double& out_yaw_rad, double& out_pitch_rad) {
    extract_world_zup_angles(axes_from_w2v_lh(w2v), out_yaw_rad, out_pitch_rad);
}

inline double unwrap_angle_delta(double prev_rad, double curr_rad) {
    double d = curr_rad - prev_rad;
    return std::atan2(std::sin(d), std::cos(d));
}

// Exact world-space Z-up (dyaw, dpitch) between two Cyberpunk LH worldToViewMatrices.
// Immune to view-space cos(pitch) yaw shrink AND sin(pitch)*cos(pitch)*(1-cos(dyaw)) fake pitch drift!
inline void extract_world_zup_delta(
    const simd::float4x4& prev_w2v,
    const simd::float4x4& curr_w2v,
    double& out_dyaw_rad,
    double& out_dpitch_rad)
{
    double y0 = 0.0, p0 = 0.0, y1 = 0.0, p1 = 0.0;
    extract_world_zup_angles(prev_w2v, y0, p0);
    extract_world_zup_angles(curr_w2v, y1, p1);
    out_dyaw_rad   = unwrap_angle_delta(y0, y1);
    out_dpitch_rad = p1 - p0;
}

// Exact camera-origin world-Z-up rotation warp matrices:
//   Turns the camera around world +Z by dyaw_rad and local right by dpitch_rad, keeping the horizon
//   100% level (ZERO Dutch-angle roll and ZERO vertical bow when turning while looking up or down!)
//   while remaining completely immune to large world-coordinate float32 precision loss.
inline void build_world_zup_rotation_warp_matrices(
    WarpMatricesGPU&      out,
    const Axes&           rendered_axes,
    float                 dyaw_rad,
    float                 dpitch_rad,
    const simd::float4x4& target_v2c,
    const simd::float4x4& rendered_v2c)
{
    double cur_pitch = std::asin(std::clamp(rendered_axes.fwd.z, -1.0, 1.0));
    constexpr double kMaxPitch = 1.43; // ~82 deg
    double eff_dp = std::clamp(cur_pitch + double(dpitch_rad), -kMaxPitch, kMaxPitch) - cur_pitch;

    Axes target_axes = turned_about_up(rendered_axes, double(dyaw_rad), eff_dp, {0.0, 0.0, 1.0});
    simd::float4x4 R_rend = make_rot_w2v_lh(rendered_axes);
    simd::float4x4 R_targ = make_rot_w2v_lh(target_axes);
    simd::float4x4 R_rel  = simd_mul(R_targ, simd_transpose(R_rend));
    simd::float4x4 R_inv  = simd_transpose(R_rel);

    simd::float4x4 inv_pt = simd_inverse(target_v2c);
    simd::float4x4 inv_pr = simd_inverse(rendered_v2c);

    out.to_drawn   = simd_mul(rendered_v2c, simd_mul(R_inv, inv_pt));
    out.from_drawn = simd_mul(target_v2c,   simd_mul(R_rel, inv_pr));
    out.to_prev    = matrix_identity_float4x4;
}

// Camera-origin pure-rotation warp matrices:
//   to_drawn   = P_rend * inv(R) * inv(P_target)
//   from_drawn = P_target * R * inv(P_rend)
// Completely eliminates float32 catastrophic cancellation from large world translations (e.g. -2604m in Night City)!
inline void build_pure_rotation_warp_matrices(
    WarpMatricesGPU&      out,
    float                 dyaw_rad,
    float                 dpitch_rad,
    const simd::float4x4& target_v2c,
    const simd::float4x4& rendered_v2c,
    bool                  has_prev      = false,
    float                 prev_dyaw_rad = 0.0f,
    float                 prev_dpitch_rad = 0.0f,
    const simd::float4x4* prev_v2c      = nullptr)
{
    simd::float4x4 R       = rotate_view_matrix(matrix_identity_float4x4, dyaw_rad, dpitch_rad, true);
    simd::float4x4 R_inv   = simd_transpose(R); // Orthogonal rotation: inverse == transpose!
    simd::float4x4 inv_pt  = simd_inverse(target_v2c);
    simd::float4x4 inv_pr  = simd_inverse(rendered_v2c);

    out.to_drawn   = simd_mul(rendered_v2c, simd_mul(R_inv, inv_pt));
    out.from_drawn = simd_mul(target_v2c,   simd_mul(R,     inv_pr));
    if (has_prev && prev_v2c) {
        simd::float4x4 Rp     = rotate_view_matrix(matrix_identity_float4x4, prev_dyaw_rad, prev_dpitch_rad, true);
        simd::float4x4 Rp_inv = simd_transpose(Rp);
        out.to_prev = simd_mul(*prev_v2c, simd_mul(Rp_inv, inv_pt));
    } else {
        out.to_prev = matrix_identity_float4x4;
    }
}

// Left-handed infinite reversed-Z projection matrix matching Cyberpunk 2077 macOS
// (verified from warp_diag.log: row2=[0,0,0,near], row3=[0,0,+1,0]).
inline simd::float4x4 make_perspective_lh_revz(float fov_y_rad, float aspect, float near_z) {
    float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    simd::float4x4 m = {0};
    m.columns[0][0] = f / aspect;
    m.columns[1][1] = f;
    m.columns[2][3] = 1.0f;
    m.columns[3][2] = near_z;
    return m;
}

// Smoothly interpolate two WorldToView matrices at fraction `t` in [0, 1] (for 2x Frame Interpolation).
inline simd::float4x4 lerp_view_matrix(const simd::float4x4& a, const simd::float4x4& b, float t) {
    double dy = 0.0, dp = 0.0;
    extract_view_rotation_delta(a, b, dy, dp);
    simd::float4x4 mid = rotate_view_matrix(a, float(dy * t), float(dp * t), true);
    // Linearly blend translation column
    mid.columns[3] = a.columns[3] * (1.0f - t) + b.columns[3] * t;
    mid.columns[3][3] = 1.0f;
    return mid;
}

// ============================================================================
// Third-person camera orbit & pose matcher (ported from chasmlol/camera_profiles.h)
// ============================================================================
namespace views {

enum Mode : unsigned { First = 0, Foot = 1, Drive = 2, Hold = 3 };
static constexpr const char* kModeNames[] = {"First person", "Third person", "Driving", "Transition"};

inline Vec3 to_local(const Axes& a, Vec3 v) { return {dot(v, a.right), dot(v, a.fwd), dot(v, a.up)}; }
inline Vec3 to_world(const Axes& a, Vec3 v) { return a.right * v.x + a.fwd * v.y + a.up * v.z; }

struct Pose {
    Mode      mode  = First;
    uintptr_t id    = 0;
    Vec3      arm   = {};  // anchor -> eye in camera's basis
    bool      valid = false;

    bool orbit() const { return mode == Foot || mode == Drive; }
    bool pause() const { return mode == Hold || (orbit() && !valid); }
};

inline bool compatible(const Pose& a, const Pose& b) {
    return a.valid && b.valid && a.mode == b.mode && a.id == b.id;
}

inline Pose interpolate(Pose a, const Pose& b, double t) {
    if (!compatible(a, b)) return {Hold};
    a.arm = a.arm * (1.0 - t) + b.arm * t;
    return a;
}

inline Vec3 orbit_delta(const Pose& p, const Axes& drawn, const Axes& aimed) {
    return to_world(aimed, p.arm) - to_world(drawn, p.arm);
}

struct Sample {
    Pose     pose;
    Vec3     eye;
    Axes     axes;
    uint64_t us = 0;
};

struct Matcher {
    Sample    samples[16]{};
    unsigned  count    = 0;
    Mode      last     = First;
    uintptr_t previous = 0;

    void record(const Sample& s) { samples[count++ % 16] = s; }

    Pose select(const Axes& axes, Vec3 eye, uint64_t now_us) {
        Pose result;
        bool matched = false, external = false;
        for (unsigned j = 0; j < count && j < 16; ++j) {
            const Sample& s = samples[(count - 1 - j) % 16];
            if (now_us - s.us > 100000) continue;
            external |= s.pose.orbit() || s.pose.mode == Hold;
            if (!(norm(s.eye - eye) <= 0.001 &&
                  norm(s.axes.fwd - axes.fwd) <= 0.00018 &&
                  norm(s.axes.right - axes.right) <= 0.00018)) {
                continue;
            }
            if (!matched) {
                result  = s.pose;
                matched = true;
            } else if (s.pose.mode != result.mode || s.pose.id != result.id) {
                result = {Hold};
            }
        }
        count = 0;
        if (!matched && (external || last != First)) result = {Hold};
        if (result.mode != Hold) {
            if (result.orbit() && (last != result.mode || previous != result.id)) result.valid = false;
            last     = result.mode;
            previous = result.id;
        } else {
            previous = 0;
        }
        return result;
    }
};

} // namespace views
} // namespace fw
