"""Straightening, orientation and PHOTO-area detection for one Polaroid."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import _line_intersect
from .formats import Format

SIDES = ("top", "right", "bottom", "left")  # unoriented side index 0..3


def quad_size(q: np.ndarray) -> tuple[int, int]:
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return max(1, int(round(w))), max(1, int(round(h)))


def _dst(w, h):
    return np.float32([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def homography(quad: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scan px -> output px for the quad mapped onto a w x h image."""
    return cv2.getPerspectiveTransform(np.float32(quad), _dst(w, h))


def warp(img: np.ndarray, quad: np.ndarray, size=None, interp=cv2.INTER_LANCZOS4) -> np.ndarray:
    """Perspective-warp the quad (TL,TR,BR,BL) out of the full-res image."""
    w, h = size or quad_size(quad)
    H, W = img.shape[:2]
    x0 = max(0, int(np.floor(quad[:, 0].min())) - 6)
    y0 = max(0, int(np.floor(quad[:, 1].min())) - 6)
    x1 = min(W, int(np.ceil(quad[:, 0].max())) + 7)
    y1 = min(H, int(np.ceil(quad[:, 1].max())) + 7)
    roi = img[y0:y1, x0:x1]
    M = cv2.getPerspectiveTransform(np.float32(quad - [x0, y0]), _dst(w, h))
    return cv2.warpPerspective(roi, M, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def rot_side_view(F: np.ndarray, side: int) -> np.ndarray:
    """View of F rotated so `side` (0 top,1 right,2 bottom,3 left) is at the top."""
    return np.rot90(F, side)


def rot_point_to_frame(x, y, side, W, H):
    """Map (x=col, y=row) in rot_side_view(F, side) back to F coordinates."""
    if side == 0:
        return x, y
    if side == 1:
        return W - 1 - y, x
    if side == 2:
        return W - 1 - x, H - 1 - y
    return y, H - 1 - x


@dataclass
class Border:
    depth_px: float  # in the frame image this was measured on
    conf: float


@dataclass
class PhotoResult:
    quad: np.ndarray  # 4x2 unoriented frame px (full res), inset applied
    k: int  # np.rot90 k to orient the frame
    conf: float
    orient_conf: float
    flags: list[str] = field(default_factory=list)
    borders_mm: dict = field(default_factory=dict)


def _subpix(arr, i):
    if 0 < i < len(arr) - 1:
        y0, y1, y2 = arr[i - 1], arr[i], arr[i + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-9:
            return i + float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
    return float(i)


def _frame_colour(Fs, ppm):
    a, b = max(1, int(0.8 * ppm)), max(2, int(2.0 * ppm))
    samples = []
    for side in range(4):
        B = rot_side_view(Fs, side)
        w = B.shape[1]
        samples.append(B[a:b, int(0.15 * w):int(0.85 * w)].reshape(-1, 3))
    s = np.concatenate(samples)
    colour = np.median(s, axis=0)
    d = np.linalg.norm(s - colour, axis=1)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) + np.median(d)
    return colour, float(sigma)


def detect_borders(Fs: np.ndarray, ppm: float) -> list[Border | None]:
    """Coarse photo-area border depth per side on a ~300 dpi float frame image."""
    colour, sigma = _frame_colour(Fs, ppm)
    T = max(12.0, 4.0 * sigma)
    out = []
    for side in range(4):
        B = rot_side_view(Fs, side)
        Bh, Bw = B.shape[:2]
        band = B[: int(0.38 * Bh), int(0.15 * Bw):int(0.85 * Bw)]
        dev = np.linalg.norm(band - colour, axis=2)
        frac = (dev > T).mean(1)
        G = np.linalg.norm(band[2:] - band[:-2], axis=2)
        score = np.zeros(len(band))
        score[1:-1] = np.percentile(G, 65, axis=1)
        dmin = max(2, int(round(0.8 * ppm)))
        L = max(2, int(round(0.5 * ppm)))
        hit = None
        for d in range(dmin, len(frac) - L):
            if frac[d] >= 0.35 and frac[d:d + L].mean() >= 0.35:
                hit = d
                break
        if hit is None:
            out.append(None)
            continue
        lo = max(dmin, hit - int(round(0.8 * ppm)))
        hi = min(len(score) - 2, hit + int(round(0.4 * ppm)) + 1)
        i = lo + int(np.argmax(score[lo:hi]))
        depth = _subpix(score, i)
        before = frac[dmin:max(dmin + 1, hit - L)].mean()
        after = frac[hit:hit + int(2 * ppm) + 1].mean()
        frame_score = np.median(score[dmin:max(dmin + 2, hit - L)])
        c_dev = np.clip((after - before - 0.15) / 0.45, 0, 1)
        c_grad = np.clip((score[i] / (frame_score + 1.0) - 2.0) / 4.0, 0, 1)
        out.append(Border(depth, float(0.6 * c_dev + 0.4 * c_grad)))
    return out


def _has_inner_band(Fs, colour, T, box, ppm) -> bool:
    """A straight frame-coloured band running across the whole photo area = this is
    really two Polaroids side by side (e.g. 2 Instax Mini look like 1 Instax Wide)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return False
    area = Fs[y0:y1, x0:x1]
    near = np.linalg.norm(area - colour, axis=2) < T
    min_w = max(2, int(round(3.0 * ppm)))  # two touching side borders are >= ~6 mm
    for frac, n in ((near.mean(0), x1 - x0), (near.mean(1), y1 - y0)):
        band = frac > 0.9
        lo, hi = int(0.2 * n), int(0.8 * n)
        run = 0
        for v in band[lo:hi]:
            run = run + 1 if v else 0
            if run >= min_w:
                return True
    return False


def _refine_border_line(F, side, depth_px, ppm, scale, n_seg=16):
    """Fit the photo edge line for one side on the full-res frame (allows slight tilt)."""
    B = rot_side_view(F, side)
    Bh, Bw = B.shape[:2]
    win = max(3, int(round(0.5 * ppm)))
    lo = max(1, int(depth_px) - win)
    hi = min(Bh - 2, int(depth_px) + win + 1)
    xs = np.linspace(0.1 * Bw, 0.9 * Bw, n_seg + 1).astype(int)
    band = B[lo - 1:hi + 1].astype(np.float32) * scale
    k = max(1, int(round(0.03 * ppm)))
    pts, wts = [], []
    for a, b in zip(xs[:-1], xs[1:]):
        seg = band[:, a:b, :3]
        if len(seg) <= 2 * k + 2:
            continue
        g = np.linalg.norm(seg[2 * k:] - seg[:-2 * k], axis=2).mean(1)
        g = cv2.GaussianBlur(g.reshape(-1, 1), (1, 0), sigmaX=0.01, sigmaY=max(0.7, 0.02 * ppm)).ravel()
        i = int(np.argmax(g))
        base = np.median(g)
        if g[i] < 2.5 * base + 3.0:
            continue
        y = lo - 1 + k + _subpix(g, i)
        pts.append(((a + b) / 2, y))
        wts.append(g[i] - base)
    if len(pts) < 5:
        return None
    P = np.array(pts)
    w = np.array(wts)
    for _ in range(3):
        A = np.vstack([np.ones(len(P)), P[:, 0]]).T
        Wm = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A * Wm, P[:, 1] * Wm.ravel(), rcond=None)
        r = P[:, 1] - A @ coef
        keep = np.abs(r) < max(0.12 * ppm, 3 * 1.4826 * np.median(np.abs(r)))
        if keep.all() or keep.sum() < 5:
            break
        P, w = P[keep], w[keep]
    if abs(coef[1]) > 0.02:  # > ~1.1 deg tilt is not a real photo edge
        return None
    return coef, len(P) / n_seg


def find_photo(F: np.ndarray, ppm: float, fmt: Format | None, inset_px: float) -> PhotoResult:
    """Find the image area inside the straightened (unoriented) frame F."""
    scale = 1.0 / 257.0 if F.dtype == np.uint16 else 1.0
    H, W = F.shape[:2]
    fr = max(1, int(round(ppm / (300 / 25.4))))
    Fs = cv2.resize(F, (W // fr, H // fr), interpolation=cv2.INTER_AREA).astype(np.float32) * scale \
        if fr > 1 else F.astype(np.float32) * scale
    Fs = Fs[..., :3]
    ppm_s = ppm * Fs.shape[1] / W
    coarse = detect_borders(Fs, ppm_s)
    # depth in full-res px (row-centre units)
    det = [None if b is None else Border((b.depth_px + 0.5) * W / Fs.shape[1] - 0.5, b.conf) for b in coarse]
    dims = [H, W, H, W]  # frame extent perpendicular to each side's opposite pair: top/bottom -> H

    flags: list[str] = []
    # ---------------- orientation
    k, orient_conf = _orientation(det, W, H, ppm, fmt, flags)
    canon_of = lambda side: (side - k) % 4  # unoriented side -> canonical side

    # ---------------- per-side borders with prior fallback
    depth = [b.depth_px if (b and b.conf >= 0.3) else None for b in det]
    confs = [b.conf if (b and b.conf >= 0.3) else 0.0 for b in det]
    if fmt is not None:
        fw_px = W if canon_of(0) in (0, 2) else H  # canonical frame width in px
        sx = fw_px / (fmt.frame_w * ppm)
        sy = (H if fw_px == W else W) / (fmt.frame_h * ppm)
        prior_border = {}
        for side in range(4):
            c = canon_of(side)
            sc = sy if c in (0, 2) else sx
            prior_border[side] = fmt.borders()[SIDES[c]] * ppm * sc
        prior_img = {0: fmt.image_h * ppm * sy, 1: fmt.image_w * ppm * sx}  # by canonical axis
        for side in range(4):  # implausible border width -> an edge inside the photo, not the border
            if depth[side] is not None and abs(depth[side] - prior_border[side]) > 0.35 * prior_border[side] + ppm:
                depth[side], confs[side] = None, 0.0
        for side in range(4):
            axis = 0 if canon_of(side) in (0, 2) else 1
            ext = dims[side]
            opp = (side + 2) % 4
            # size sanity check when both are detected
            if depth[side] is not None and depth[opp] is not None:
                img_dim = ext - depth[side] - depth[opp]
                if abs(img_dim / prior_img[axis] - 1) > 0.06:
                    weaker = side if confs[side] < confs[opp] else opp
                    if confs[weaker] < 0.7:
                        depth[weaker], confs[weaker] = None, 0.0
                    else:
                        if "photo_size_mismatch" not in flags:
                            flags.append("photo_size_mismatch")
        for side in range(4):
            if depth[side] is None:
                opp = (side + 2) % 4
                axis = 0 if canon_of(side) in (0, 2) else 1
                if depth[opp] is not None:
                    depth[side] = dims[side] - depth[opp] - prior_img[axis]
                else:
                    depth[side] = prior_border[side]
                if "photo_fallback" not in flags:
                    flags.append("photo_fallback")
    else:
        known = [d for d in depth if d is not None]
        for side in range(4):
            if depth[side] is None:
                depth[side] = min(known) if known else 0.05 * dims[side]
                if "photo_fallback" not in flags:
                    flags.append("photo_fallback")

    # ---------------- sanity: no frame-coloured band through the photo area
    f = Fs.shape[1] / W
    box = ((depth[3] + 0.5) * f, (depth[0] + 0.5) * f, (W - depth[1] - 0.5) * f, (H - depth[2] - 0.5) * f)
    colour, sigma = _frame_colour(Fs, ppm_s)
    if _has_inner_band(Fs, colour, max(12.0, 4.0 * sigma), box, ppm_s):
        flags.append("photo_band")

    # ---------------- precise lines on the full-res frame
    lines = []
    for side in range(4):
        Bw = W if side in (0, 2) else H
        coef = None
        if confs[side] > 0:
            res = _refine_border_line(F, side, depth[side], ppm, scale)
            if res is not None:
                coef = res[0]
        if coef is None:
            coef = np.array([depth[side], 0.0])
        coef = coef + [inset_px, 0.0]
        pA = rot_point_to_frame(0.0, coef[0], side, W, H)
        pB = rot_point_to_frame(float(Bw - 1), coef[0] + coef[1] * (Bw - 1), side, W, H)
        pA, pB = np.array(pA, float), np.array(pB, float)
        lines.append((pA, (pB - pA) / np.linalg.norm(pB - pA)))
    quad = []
    for i in range(4):
        c = _line_intersect(*lines[i - 1], *lines[i])
        quad.append(c if c is not None else np.array([W / 2, H / 2]))
    quad = np.array(quad)

    photo_conf = float(np.mean([max(c, 0.2 if c == 0 else c) for c in confs]))
    borders_mm = {SIDES[canon_of(s)]: round(float(depth[s] + 0.5) / ppm, 2) for s in range(4)}
    return PhotoResult(quad, k, photo_conf, orient_conf, flags, borders_mm)


def _orientation(det, W, H, ppm, fmt, flags):
    """Pick np.rot90 k so that the thick border ends up at the bottom."""
    widths = [b.depth_px if (b and b.conf >= 0.3) else None for b in det]
    strong = [b.depth_px if (b and b.conf >= 0.6) else None for b in det]
    portrait_k = 0 if H >= W else 1

    def k_for_bottom(side):
        return (side - 2) % 4

    if fmt is not None:
        canon_portrait = fmt.frame_h >= fmt.frame_w
        same = (H >= W) == canon_portrait
        cands = (0, 2) if same else (1, 3)
        if not fmt.has_thick_bottom:
            return k_for_bottom(cands[1]), 1.0
        a, b = (widths[c] for c in cands)
        thick = fmt.image_bottom * ppm
        thin = fmt.image_top * ppm
        if a is not None and b is not None:
            hi, lo = max(a, b), min(a, b)
            side = cands[0] if a > b else cands[1]
            if hi > 1.5 * lo:
                return k_for_bottom(side), 1.0
        elif (a is not None) != (b is not None) and (strong[cands[0]] is not None or strong[cands[1]] is not None):
            # only one of the two candidate sides measured: decide only from a strong measurement
            known, side = (a, cands[0]) if a is not None else (b, cands[1])
            other = cands[1] if side == cands[0] else cands[0]
            if abs(known - thick) < 0.3 * thick:
                return k_for_bottom(side), 0.7
            if abs(known - thin) < 0.5 * thin + 0.5 * ppm:
                return k_for_bottom(other), 0.7
        flags.append("orientation_ambiguous")
        return (k_for_bottom(cands[1]) if same else portrait_k), 0.3

    known = [(w, s) for s, w in enumerate(widths) if w is not None]
    if known:
        w_max, s_max = max(known)
        opp = widths[(s_max + 2) % 4]
        if opp is not None and w_max > 1.5 * opp:
            return k_for_bottom(s_max), 0.8
    flags.append("orientation_ambiguous")
    return portrait_k, 0.3
