"""Sub-pixel refinement of a Polaroid's outer edges on the full-resolution scan.

For each side, short profiles perpendicular to the coarse edge are sampled
straight from the full-res image with cv2.remap (no copy of the scan is made).
The edge is the strongest background->Polaroid rise in colour distance from
the background, located with a parabolic sub-pixel fit. A robust line is
fitted per side and the corners are the line intersections.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detect import _line_intersect


@dataclass
class SideFit:
    point: np.ndarray
    direction: np.ndarray
    inlier_frac: float
    rms_mm: float
    ok: bool


def _value_scale(img: np.ndarray) -> float:
    return 1.0 / 257.0 if img.dtype == np.uint16 else 1.0


def _fit_line_robust(P: np.ndarray, tol: float):
    vx, vy, x0, y0 = cv2.fitLine(P.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    p, d = np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)
    for _ in range(2):
        n = np.array([-d[1], d[0]])
        r = (P - p) @ n
        inl = np.abs(r) < max(tol, 3.0 * 1.4826 * np.median(np.abs(r)))
        if inl.sum() < 4:
            break
        vx, vy, x0, y0 = cv2.fitLine(P[inl].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        p, d = np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)
    n = np.array([-d[1], d[0]])
    r = (P - p) @ n
    inl = np.abs(r) < tol
    return p, d, inl, r


def refine_side(img, p0, p1, outward, bg_colour, ppm, search_mm=1.5):
    L = float(np.linalg.norm(p1 - p0))
    t = (p1 - p0) / L
    n = outward
    N = int(np.clip(L / (0.4 * ppm), 24, 240))
    s = np.linspace(0.08, 0.92, N)
    S = max(4, int(round(search_mm * ppm)))
    offs = np.arange(S, -S - 1, -1, dtype=np.float64)  # outside -> inside
    tj = np.array([-1.0, 0.0, 1.0]) * max(1.0, 0.03 * ppm)
    base = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
    coords = (base[:, None, None, :] + offs[None, :, None, None] * n[None, None, None, :]
              + tj[None, None, :, None] * t[None, None, None, :])
    M = len(offs)
    mx = coords[..., 0].reshape(N, M * 3).astype(np.float32)
    my = coords[..., 1].reshape(N, M * 3).astype(np.float32)
    prof = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    prof = prof.reshape(N, M, 3, -1).astype(np.float32).mean(2) * _value_scale(img)
    f = np.linalg.norm(prof[..., :3] - bg_colour, axis=2)
    sig = max(0.7, 0.03 * ppm)
    f = cv2.GaussianBlur(f, (0, 0), sigmaX=sig, sigmaY=0.01)
    k = max(1, int(round(0.04 * ppm)))
    df = np.zeros_like(f)
    df[:, k:-k] = f[:, 2 * k:] - f[:, :-2 * k]
    j = np.clip(np.argmax(df, axis=1), 1, M - 2)
    rows = np.arange(N)
    y0, y1, y2 = df[rows, j - 1], df[rows, j], df[rows, j + 1]
    den = y0 - 2 * y1 + y2
    delta = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
    delta = np.clip(delta, -1, 1)
    pos = offs[0] - (j + delta)  # offset along outward normal
    half = M // 2
    f_out = f[:, :half].min(1)
    f_in = f[:, -max(3, M // 4):].mean(1)
    contrast = f_in - f_out
    good = (contrast > 18.0) & (y1 > 0.15 * contrast) & (j > k) & (j < M - 1 - k)
    pts = base + pos[:, None] * n[None, :]
    tol = max(1.0, 0.12 * ppm)
    if good.sum() < max(6, 0.3 * N):
        return SideFit(p0.copy(), t.copy(), float(good.mean()), float("nan"), False), pts[good]
    p, d, inl, r = _fit_line_robust(pts[good], tol)
    if d @ t < 0:
        d = -d
    inlier_frac = float(inl.sum()) / N
    rms = float(np.sqrt(np.mean(r[inl] ** 2))) / ppm if inl.any() else float("nan")
    return SideFit(p, d, inlier_frac, rms, inlier_frac >= 0.3), pts[good][inl]


def refine_quad(img, quad, bg_colour, ppm, search_mm=1.5):
    """Refine a clockwise quad (full-res px). Returns (quad, side fits, edge points)."""
    quad = np.asarray(quad, np.float64)
    centre = quad.mean(0)
    fits, edge_pts = [], []
    for i in range(4):
        p0, p1 = quad[i], quad[(i + 1) % 4]
        t = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.array([t[1], -t[0]])
        if n @ ((p0 + p1) / 2 - centre) < 0:
            n = -n
        fit, pts = refine_side(img, p0, p1, n, bg_colour, ppm, search_mm)
        fits.append(fit)
        edge_pts.append(pts)
    # weak side (e.g. touching a neighbour): keep its coarse position but make it
    # parallel to the opposite refined side
    lines = []
    for i, fit in enumerate(fits):
        if fit.ok:
            lines.append((fit.point, fit.direction))
            continue
        opp = fits[(i + 2) % 4]
        p0, p1 = quad[i], quad[(i + 1) % 4]
        mid = (p0 + p1) / 2
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        if opp.ok:
            od = -opp.direction if opp.direction @ d < 0 else opp.direction
            d = od
        lines.append((mid, d))
    out = []
    for i in range(4):
        c = _line_intersect(*lines[i - 1], *lines[i])
        if c is None or np.linalg.norm(c - quad[i]) > 3 * ppm:
            c = quad[i]
        out.append(c)
    return np.array(out), fits, edge_pts
