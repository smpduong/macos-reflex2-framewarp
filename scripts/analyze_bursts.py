#!/usr/bin/env python3
"""
Standardized Sub-Pixel Burst Analyzer & Scorecard for macOS Reflex 2 Frame Warp.
Measures true pixel motion of PRE-WARP vs POST-WARP frames via 2D FFT parabolic
phase correlation, compensating for exact cos(pitch) world-Z-up projection scaling.
"""
import argparse
import csv
import glob
import math
import os
import sys
import numpy as np
from PIL import Image


def phase_shift(a: np.ndarray, b: np.ndarray):
    """Return (dx, dy, peak_corr) of image b relative to image a in central crop."""
    h, w = a.shape
    y0, y1 = int(h * 0.20), int(h * 0.80)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    fa = a[y0:y1, x0:x1].astype(np.float32)
    fb = b[y0:y1, x0:x1].astype(np.float32)
    fa -= fa.mean()
    fb -= fb.mean()
    win = np.outer(np.hanning(fa.shape[0]), np.hanning(fa.shape[1])).astype(np.float32)
    FA = np.fft.rfft2(fa * win)
    FB = np.fft.rfft2(fb * win)
    R = FA * np.conj(FB)
    R /= (np.abs(R) + 1e-8)
    cc = np.fft.irfft2(R, s=fa.shape)
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    H, W = cc.shape

    def sub(c, i, N):
        im = (i - 1) % N
        ip = (i + 1) % N
        denom = c[im] - 2.0 * c[i] + c[ip]
        off = 0.5 * (c[im] - c[ip]) / denom if abs(denom) > 1e-9 else 0.0
        val = i + off
        if val > N / 2:
            val -= N
        return val

    dy = sub(cc[:, ix], iy, H)
    dx = sub(cc[iy, :], ix, W)
    return -dx, -dy, float(cc[iy, ix])


def analyze_burst(d: str, verbose: bool = False):
    csv_path = os.path.join(d, "burst_metrics.csv")
    if not os.path.exists(csv_path):
        return None
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        return None

    imgs = []
    for i in range(len(rows)):
        p = os.path.join(d, f"frame_{i:02d}.png")
        if not os.path.exists(p):
            return None
        im = np.array(Image.open(p).convert("L"))
        W = im.shape[1] // 2
        imgs.append((im[:, :W], im[:, W:]))

    fi_on = any(r["interp"] == "1" for r in rows)
    da_on = any(r["da"] == "1" for r in rows)
    dups = sum(1 for r in rows if r.get("fi_dup", "0") == "1")

    errs_x, errs_y, stop_drifts = [], [], []
    dpitches, warps, ages, pitches = [], [], [], []
    pre_moves = []

    for i, r in enumerate(rows):
        dp = float(r["dpitch_deg"])
        w = float(r["warp_deg"])
        age = float(r["gpu_age_ms"])
        pitch_deg = float(r.get("pitch_deg", "0.0") or 0.0)
        dpitches.append(dp)
        warps.append(w)
        ages.append(age)
        pitches.append(pitch_deg)
        if i == 0:
            continue

        prx, pry, prc = phase_shift(imgs[i - 1][0], imgs[i][0])
        pox, poy, poc = phase_shift(imgs[i - 1][1], imgs[i][1])
        pre_moves.append(math.hypot(prx, pry))

        dmx = float(r["cur_mx"]) - float(rows[i - 1]["cur_mx"])
        dmy = float(r["cur_my"]) - float(rows[i - 1]["cur_my"])
        cx = float(r["calib_x"])
        cy = float(r["calib_y"])
        cos_p = math.cos(math.radians(pitch_deg))
        # Cyberpunk 16:10 (fx=0.92246, fy=1.47594) on 640x400 half-frame
        exp_x = dmx * cx * cos_p * (640.0 * 0.5 * 0.92246)
        exp_y = -dmy * cy * (400.0 * 0.5 * 1.47594)
        ex = pox - exp_x
        ey = poy - exp_y

        if poc > 0.08:
            errs_x.append(abs(ex))
            errs_y.append(abs(ey))
            # True settled stop lock: mouse stopped AND rendered frame caught up (|PRE| < 2px)
            if abs(dmx) < 0.05 and abs(dmy) < 0.05 and math.hypot(prx, pry) < 2.0:
                stop_drifts.append(math.hypot(pox, poy))

        if verbose:
            print(
                f"  f{i:02d} fi={r['fi_num']} int={r['interp']} da={r['da']} dup={r['fi_dup']} "
                f"age={age:5.1f}ms w={w:5.2f} dy={float(r['dyaw_deg']):6.2f} dp={dp:6.2f} el={pitch_deg:5.1f} | "
                f"PRE=({prx:6.2f},{pry:5.2f}) POST=({pox:6.2f},{poy:5.2f}) EXP=({exp_x:6.2f},{exp_y:5.2f}) "
                f"ERR=({ex:+5.2f},{ey:+5.2f}) c={poc:.2f}"
            )

    mean_ex = float(np.mean(errs_x)) if errs_x else float("nan")
    max_ex = float(np.max(errs_x)) if errs_x else float("nan")
    mean_ey = float(np.mean(errs_y)) if errs_y else float("nan")
    max_dp = float(np.max(np.abs(dpitches))) if dpitches else 0.0
    stop_px = float(np.max(stop_drifts)) if stop_drifts else float("nan")
    moved = (max(pre_moves) > 0.5) if pre_moves else False

    verdict = "PASS"
    if not moved:
        verdict = "NO_MOVE"
    elif (not math.isnan(mean_ex) and mean_ex > 1.5) or (not math.isnan(stop_px) and stop_px > 0.5) or max_dp > 3.0:
        verdict = "FAIL"
    elif (not math.isnan(mean_ex) and mean_ex > 0.6) or max_dp > 1.0:
        verdict = "WARN"

    return {
        "name": os.path.basename(d),
        "fi": "ON" if fi_on else "OFF",
        "da": 1 if da_on else 0,
        "dups": dups,
        "mean_ex": mean_ex,
        "max_ex": max_ex,
        "mean_ey": mean_ey,
        "max_dp": max_dp,
        "stop_px": stop_px,
        "avg_warp": float(np.mean(warps)),
        "max_warp": float(np.max(warps)),
        "avg_age": float(np.mean(ages)),
        "avg_pitch": float(np.mean(pitches)),
        "cx": float(rows[-1]["calib_x"]),
        "cy": float(rows[-1]["calib_y"]),
        "verdict": verdict,
    }


def print_table(results):
    hdr = (
        f"{'Burst':<38} {'FI':>3} {'DA':>2} {'Dup':>3} {'Age':>6} {'WarpAvg/Max':>12} "
        f"{'ErrX(avg/max)':>14} {'ErrY':>6} {'MaxDP':>6} {'Stop':>6} {'Verdict':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ex_s = f"{r['mean_ex']:4.2f}/{r['max_ex']:4.2f}px" if not math.isnan(r["mean_ex"]) else "   n/a   "
        ey_s = f"{r['mean_ey']:4.2f}px" if not math.isnan(r["mean_ey"]) else "  n/a "
        st_s = f"{r['stop_px']:4.2f}px" if not math.isnan(r["stop_px"]) else "  --  "
        wp_s = f"{r['avg_warp']:4.1f}/{r['max_warp']:4.1f}°"
        print(
            f"{r['name']:<38} {r['fi']:>3} {r['da']:>2} {r['dups']:>3} {r['avg_age']:5.1f}ms "
            f"{wp_s:>12} {ex_s:>14} {ey_s:>6} {r['max_dp']:5.2f}° {st_s:>6} {r['verdict']:>7}"
        )


def main():
    ap = argparse.ArgumentParser(description="Analyze macOS Reflex 2 Frame Warp 90 FPS GPU bursts.")
    ap.add_argument("patterns", nargs="*", help="Burst directory paths or prefixes under test_results/snaps/")
    ap.add_argument("--snaps-dir", default="test_results/snaps", help="Base snaps directory")
    ap.add_argument("--latest", type=int, default=0, help="Analyze N most recent bursts")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-frame details")
    args = ap.parse_args()

    dirs = []
    if args.latest > 0:
        all_d = [p for p in glob.glob(os.path.join(args.snaps_dir, "*")) if os.path.isdir(p)]
        all_d.sort(key=os.path.getmtime, reverse=True)
        dirs = list(reversed(all_d[: args.latest]))
    elif args.patterns:
        for pat in args.patterns:
            if os.path.isdir(pat):
                dirs.append(pat)
            else:
                matches = sorted(glob.glob(os.path.join(args.snaps_dir, pat + "*")))
                dirs.extend([m for m in matches if os.path.isdir(m)])
    else:
        all_d = [p for p in glob.glob(os.path.join(args.snaps_dir, "*")) if os.path.isdir(p)]
        all_d.sort(key=os.path.getmtime, reverse=True)
        dirs = list(reversed(all_d[:5]))

    if not dirs:
        print("No matching burst directories found.", file=sys.stderr)
        return 1

    results = []
    for d in dirs:
        if args.verbose:
            print(f"\n=== {os.path.basename(d)} ===")
        r = analyze_burst(d, verbose=args.verbose)
        if r:
            results.append(r)

    if not results:
        print("No valid bursts analyzed.", file=sys.stderr)
        return 1

    print()
    print_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
