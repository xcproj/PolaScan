"""Synthetic flatbed scans of Polaroids with ground truth, for tests and the demo scanner."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .formats import DEFAULT_FORMATS, Format

BED_MM = (216.0, 297.0)  # A4-ish flatbed (w, h)

FRAME_COLOURS = {
    "white": (238, 236, 228),
    "black": (28, 28, 30),
    "paperblack": (16, 16, 18),  # same as the black paper: frame invisible
    "blue": (40, 90, 170),
    "pink": (225, 120, 160),
    "yellow": (235, 200, 60),
    "green": (60, 140, 90),
}
BACKGROUNDS = {"dark": (16, 16, 18), "light": (232, 232, 230)}


@dataclass
class Truth:
    format_key: str
    angle: float  # CCW degrees, thick border at bottom = 0
    frame_quad: np.ndarray  # 4x2 TL,TR,BR,BL in canonical orientation (scan px)
    photo_quad: np.ndarray


@dataclass
class SynthScan:
    image: np.ndarray
    dpi: float
    truths: list[Truth] = field(default_factory=list)
    background: str = "dark"


def _photo_content(w: int, h: int, style: str, rng: np.random.Generator) -> np.ndarray:
    if style == "dark":
        base = rng.uniform(10, 50, 3)
        img = np.full((h, w, 3), base, np.float32)
        n_shapes = 15
        lo, hi = 0, 90
    elif style == "bright":
        base = rng.uniform(200, 225, 3)
        img = np.full((h, w, 3), base, np.float32)
        n_shapes = 6
        lo, hi = 170, 230
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        c0, c1 = rng.uniform(20, 235, 3), rng.uniform(20, 235, 3)
        t = (yy / h)[..., None]
        img = c0 * (1 - t) + c1 * t
        n_shapes = 40 if style == "busy" else 12
        lo, hi = 0, 255
    for _ in range(n_shapes):
        col = tuple(float(v) for v in rng.uniform(lo, hi, 3))
        kind = rng.integers(3)
        if kind == 0:
            c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.circle(img, c, int(rng.integers(w // 30, w // 4)), col, -1, cv2.LINE_AA)
        elif kind == 1:
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.line(img, p1, p2, col, int(rng.integers(2, max(3, w // 40))), cv2.LINE_AA)
        else:
            pts = rng.integers(0, [w, h], size=(int(rng.integers(3, 6)), 2)).astype(np.int32)
            cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
    img += rng.normal(0, 4, img.shape).astype(np.float32)
    return img


def render_polaroid(fmt: Format, dpi: float, frame_colour, style: str, rng, writing: bool = False):
    """Upright polaroid (float32 RGB) + alpha + local frame/photo quads."""
    ppm = dpi / 25.4
    W, H = round(fmt.frame_w * ppm), round(fmt.frame_h * ppm)
    img = np.empty((H, W, 3), np.float32)
    img[:] = frame_colour
    img += rng.normal(0, 2.0, img.shape).astype(np.float32)  # paper texture
    x0, y0 = fmt.image_side * ppm, fmt.image_top * ppm
    iw, ih = fmt.image_w * ppm, fmt.image_h * ppm
    xi0, yi0, xi1, yi1 = round(x0), round(y0), round(x0 + iw), round(y0 + ih)
    img[yi0:yi1, xi0:xi1] = _photo_content(xi1 - xi0, yi1 - yi0, style, rng)
    if writing:  # pen scribble in the bottom border
        ink = (30, 30, 120) if np.mean(frame_colour) > 100 else (230, 230, 230)
        yb = int((yi1 + H) / 2)
        for _ in range(12):
            x = int(rng.uniform(W * 0.15, W * 0.7))
            pts = np.array([[x + rng.uniform(-8, 8) * ppm / 4, yb + rng.uniform(-3, 3) * ppm]
                            for _ in range(4)], np.int32)
            cv2.polylines(img, [pts], False, ink, max(1, round(0.3 * ppm)), cv2.LINE_AA)
    alpha = np.zeros((H, W), np.float32)
    r = round(1.0 * ppm)  # rounded corners
    cv2.rectangle(alpha, (r, 0), (W - 1 - r, H - 1), 1.0, -1)
    cv2.rectangle(alpha, (0, r), (W - 1, H - 1 - r), 1.0, -1)
    for cx, cy in ((r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)):
        cv2.circle(alpha, (cx, cy), r, 1.0, -1, cv2.LINE_AA)
    frame_q = np.array([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5], [-0.5, H - 0.5]])
    photo_q = np.array([[xi0 - 0.5, yi0 - 0.5], [xi1 - 0.5, yi0 - 0.5],
                        [xi1 - 0.5, yi1 - 0.5], [xi0 - 0.5, yi1 - 0.5]])
    return img, alpha, frame_q, photo_q


def _corners(cx, cy, w, h, angle_deg):
    a = np.deg2rad(angle_deg)
    # CCW on screen (y down): x' = x cos + y sin, y' = -x sin + y cos
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    local = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return local @ R.T + [cx, cy]


def _sat_separated(p: np.ndarray, q: np.ndarray, gap: float) -> bool:
    for poly in (p, q):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]]) / np.hypot(*e)
            pp, qq = p @ n, q @ n
            if pp.max() + gap <= qq.min() or qq.max() + gap <= pp.min():
                return True
    return False


def compose(placements, dpi=300.0, background="dark", seed=0, bed_mm=BED_MM,
            noise=2.0, blur=0.6, specks=0) -> SynthScan:
    """placements: list of dicts {fmt, cx_mm, cy_mm, angle, colour, style, writing}."""
    rng = np.random.default_rng(seed)
    ppm = dpi / 25.4
    BW, BH = round(bed_mm[0] * ppm), round(bed_mm[1] * ppm)
    bg = np.array(BACKGROUNDS[background], np.float32)
    yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float32)
    shade = 1.0 + 0.04 * np.sin(xx / BW * 2.1 + 0.3) * np.cos(yy / BH * 1.7)
    bed = bg[None, None, :] * shade[..., None]
    del yy, xx, shade
    truths = []
    for pl in placements:
        fmt = pl["fmt"]
        img, alpha, fq, pq = render_polaroid(fmt, dpi, FRAME_COLOURS[pl.get("colour", "white")],
                                             pl.get("style", "busy"), rng, pl.get("writing", False))
        H, W = alpha.shape
        cx, cy = pl["cx_mm"] * ppm, pl["cy_mm"] * ppm
        M = cv2.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), pl["angle"], 1.0)
        M[:, 2] += [cx - (W - 1) / 2, cy - (H - 1) / 2]
        warped = cv2.warpAffine(img, M, (BW, BH), flags=cv2.INTER_LINEAR, borderValue=0)
        a = cv2.warpAffine(alpha, M, (BW, BH), flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
        bed = bed * (1 - a) + warped * a
        del warped, a
        tf = lambda q: (np.hstack([q, np.ones((4, 1))]) @ M.T)
        truths.append(Truth(fmt.key, pl["angle"] % 360, tf(fq), tf(pq)))
    for _ in range(specks):  # dust
        c = (int(rng.integers(0, BW)), int(rng.integers(0, BH)))
        cv2.circle(bed, c, int(rng.integers(1, 4)), (200, 200, 200), -1)
    if blur:
        bed = cv2.GaussianBlur(bed, (0, 0), blur)
    bed += rng.normal(0, noise, bed.shape).astype(np.float32)
    out = np.clip(bed + 0.5, 0, 255).astype(np.uint8)
    return SynthScan(out, dpi, truths, background)


def random_layout(rng, formats, n, min_gap_mm=1.0, max_gap_mm=None, bed_mm=BED_MM,
                  angle_range=(0, 360), tries=4000):
    """Random non-overlapping placements (min edge-to-edge gap via SAT)."""
    placed, polys = [], []
    for _ in range(tries):
        if len(placed) == n:
            break
        fmt = formats[rng.integers(len(formats))]
        ang = float(rng.uniform(*angle_range))
        d = np.hypot(fmt.frame_w, fmt.frame_h) / 2
        cx = rng.uniform(d * 0.75, bed_mm[0] - d * 0.75)
        cy = rng.uniform(d * 0.75, bed_mm[1] - d * 0.75)
        poly = _corners(cx, cy, fmt.frame_w, fmt.frame_h, ang)
        if poly.min() < 1.5 or (poly[:, 0] > bed_mm[0] - 1.5).any() or (poly[:, 1] > bed_mm[1] - 1.5).any():
            continue
        if not all(_sat_separated(poly, q, min_gap_mm) for q in polys):
            continue
        if max_gap_mm is not None and polys and all(_sat_separated(poly, q, max_gap_mm) for q in polys):
            continue  # want it close to at least one other
        placed.append({"fmt": fmt, "cx_mm": cx, "cy_mm": cy, "angle": ang})
        polys.append(poly)
    return placed


def grid_layout(fmt, cols, rows, gap_mm=3.0, jitter_deg=4.0, rng=None, bed_mm=BED_MM, rotate90=False):
    rng = rng or np.random.default_rng(0)
    fw, fh = (fmt.frame_h, fmt.frame_w) if rotate90 else (fmt.frame_w, fmt.frame_h)
    tw, th = cols * fw + (cols - 1) * gap_mm, rows * fh + (rows - 1) * gap_mm
    ox, oy = (bed_mm[0] - tw) / 2, (bed_mm[1] - th) / 2
    out, polys = [], []
    min_gap = min(0.3, gap_mm / 2)
    for r in range(rows):
        for c in range(cols):
            base = 90.0 if rotate90 else 0.0
            if rng.random() < 0.5:
                base += 180.0
            cx, cy = ox + c * (fw + gap_mm) + fw / 2, oy + r * (fh + gap_mm) + fh / 2
            j = jitter_deg
            hx, hy = fw / 2 + (gap_mm - min_gap) / 2, fh / 2 + (gap_mm - min_gap) / 2
            for _ in range(60):  # shrink the tilt until it stays inside its own cell
                ang = base + float(rng.uniform(-j, j))
                poly = _corners(cx, cy, fmt.frame_w, fmt.frame_h, ang)
                if (np.abs(poly[:, 0] - cx).max() <= hx and np.abs(poly[:, 1] - cy).max() <= hy
                        and all(_sat_separated(poly, q, min_gap) for q in polys)):
                    break
                j *= 0.8
            else:
                ang = base
            out.append({"fmt": fmt, "cx_mm": cx, "cy_mm": cy, "angle": ang})
            polys.append(poly)
    return out


def random_scan(seed: int, dpi=200.0, background="dark") -> SynthScan:
    """A random realistic batch, used by the demo scanner."""
    rng = np.random.default_rng(seed)
    fmts = DEFAULT_FORMATS
    n = int(rng.integers(1, 7))
    pls = random_layout(rng, fmts, n, min_gap_mm=float(rng.uniform(0.5, 6)))
    colours = ["white"] * 6 + ["blue", "pink", "yellow", "green"]
    if background == "light":
        colours = ["black"] * 4 + ["blue", "green"]
    for p in pls:
        p["colour"] = colours[rng.integers(len(colours))]
        p["style"] = ["busy", "plain", "dark", "bright"][rng.integers(4)]
        p["writing"] = bool(rng.random() < 0.3)
    return compose(pls, dpi=dpi, background=background, seed=seed, specks=int(rng.integers(0, 20)))
