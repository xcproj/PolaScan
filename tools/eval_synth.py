"""Randomized accuracy sweep on synthetic scans.

    python tools/eval_synth.py --n 60 --dpi 300 [--save-failures out_dir]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from helpers import evaluate, summarize  # noqa: E402
from polascan import synth  # noqa: E402
from polascan.formats import DEFAULT_FORMATS  # noqa: E402


def make(seed, dpi):
    rng = np.random.default_rng(seed)
    kind = seed % 5
    bg = "light" if kind == 4 else "dark"
    if kind == 0:  # tight random, mixed small formats
        pls = synth.random_layout(rng, DEFAULT_FORMATS[1:4], int(rng.integers(3, 7)), min_gap_mm=0.3, max_gap_mm=1.5)
    elif kind == 1:  # grid with tilt
        f = DEFAULT_FORMATS[int(rng.integers(len(DEFAULT_FORMATS) - 1))]  # 2 Instax Wide don't fit across
        cols, rows = (2, 2) if f.frame_w > 80 else (2, 3)
        pls = synth.grid_layout(f, cols, rows, gap_mm=float(rng.uniform(0.5, 4)), jitter_deg=6, rng=rng)
    elif kind == 2:  # flush touching pair/triple, aligned
        f = DEFAULT_FORMATS[1:4][int(rng.integers(3))]
        a = float(rng.choice([0, 90, 180, 270]))
        w = f.frame_h if a % 180 else f.frame_w
        n = min(int(rng.integers(2, 4)), int((216 - 32) // w))
        pls = [{"fmt": f, "cx_mm": 30 + w / 2 + i * w, "cy_mm": 150, "angle": a} for i in range(n)]
    else:  # anything goes
        pls = synth.random_layout(rng, DEFAULT_FORMATS, int(rng.integers(1, 7)), min_gap_mm=1.0)
    colours = ["black", "blue", "green"] if bg == "light" else ["white"] * 5 + ["blue", "pink", "yellow"]
    for p in pls:
        p["colour"] = colours[rng.integers(len(colours))]
        p["style"] = ["busy", "plain", "dark", "bright"][rng.integers(4)]
        p["writing"] = bool(rng.random() < 0.3)
    return kind, synth.compose(pls, dpi=dpi, background=bg, seed=seed, specks=int(rng.integers(0, 15)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--dpi", type=float, default=300)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    stats = {k: {"scans": 0, "ok": 0, "pol": 0, "frame": [], "photo": [], "review": 0} for k in range(5)}
    t0 = time.time()
    for seed in range(args.start, args.start + args.n):
        kind, scan = make(seed, args.dpi)
        res, matches = evaluate(scan)
        s = stats[kind]
        s["scans"] += 1
        good = len(res.detections) == len(scan.truths) and all(
            m and m["format_ok"] and m["angle_err"] < 1 and m["frame_err_mm"] < (0.8 if kind == 2 else 0.3)
            and m["photo_err_mm"] < (1.0 if kind == 2 else 0.5) for m in matches)
        s["ok"] += good
        s["review"] += res.needs_review(0.7)
        for m in matches:
            if m:
                s["pol"] += 1
                s["frame"].append(m["frame_err_mm"])
                s["photo"].append(m["photo_err_mm"])
        if not good:
            print(f"seed {seed} kind {kind} FAIL\n{summarize(res, matches)}")
    names = ["tight-random", "grid", "flush-touching", "random", "light-bg"]
    print(f"\n{'kind':<15}{'scans':>6}{'ok':>5}{'review':>8}{'frame p95 mm':>14}{'photo p95 mm':>14}")
    for k, s in stats.items():
        if s["scans"]:
            print(f"{names[k]:<15}{s['scans']:>6}{s['ok']:>5}{s['review']:>8}"
                  f"{np.percentile(s['frame'], 95) if s['frame'] else float('nan'):>14.3f}"
                  f"{np.percentile(s['photo'], 95) if s['photo'] else float('nan'):>14.3f}")
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
