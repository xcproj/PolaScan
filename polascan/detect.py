"""Coarse Polaroid detection on a downscaled copy of the scan.

Steps:
  1. sample the background colour from the scan border (dark or light hint)
  2. foreground = colour distance from background > noise-based threshold
  3. per blob, re-threshold at half its own frame contrast to open thin seams
     between nearly-touching Polaroids
  4. validate each blob on its own (size vs format priors, rectangularity)
  5. split blobs that look like several touching Polaroids
     (erosion cores -> Voronoi split, then format-prior rectangle decomposition)
  6. fit a quadrilateral to each blob's contour with per-side line fits
All coordinates here are in detection-image pixels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .formats import Format, match_frame, match_image_area

SINGLE_RECT_MIN = 0.93  # blob area / min-area-rect area for a clean single Polaroid
SIZE_TOL = 0.08  # max relative size error vs a format prior


@dataclass
class Background:
    colour: np.ndarray  # RGB float, 0..255 scale
    sigma: float  # noise of colour distance in background
    suspicious: bool  # doesn't look like the chosen dark/light setting


@dataclass
class Candidate:
    quad: np.ndarray  # 4x2 float, clockwise from top-left-ish, detection px
    flags: list[str] = field(default_factory=list)
    format_key: str | None = None
    size_err: float = 1.0
    rectangularity: float = 0.0
    contour: np.ndarray | None = None


def make_small(img: np.ndarray, factor: int) -> np.ndarray:
    """Exact box-downscale by an integer factor, float32 on a 0..255 scale."""
    h, w = img.shape[:2]
    if factor > 1:
        view = img[: h // factor * factor, : w // factor * factor]
        small = cv2.resize(view, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
    else:
        small = img
    small = small.astype(np.float32)
    if img.dtype == np.uint16:
        small *= 1.0 / 257.0
    return small


def small_to_full(pts: np.ndarray, factor: int) -> np.ndarray:
    return pts * factor + (factor - 1) / 2.0


def full_to_small(pts: np.ndarray, factor: int) -> np.ndarray:
    return (pts - (factor - 1) / 2.0) / factor


def estimate_background(small: np.ndarray, mode: str) -> Background:
    h, w = small.shape[:2]
    b = max(4, int(0.03 * min(h, w)))
    strip = np.concatenate([small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
                            small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3)])
    lum = strip.mean(1)
    med = np.median(lum)
    cand = strip[lum <= med] if mode == "dark" else strip[lum >= med]
    q = np.clip(cand // 8, 0, 31).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    k = vals[np.argmax(counts)]
    centre = (np.array([k // 1024, (k // 32) % 32, k % 32]) + 0.5) * 8
    near = cand[np.linalg.norm(cand - centre, axis=1) < 30]
    colour = np.median(near, axis=0) if len(near) else centre
    d = np.linalg.norm(near - colour, axis=1) if len(near) else np.array([3.0])
    sigma = float(max(1.0, 1.4826 * np.median(np.abs(d - np.median(d))) + np.median(d) * 0.5))
    lum_bg = float(colour.mean())
    suspicious = (mode == "dark" and lum_bg > 110) or (mode == "light" and lum_bg < 145)
    return Background(colour.astype(np.float32), sigma, suspicious)


def colour_distance(img: np.ndarray, colour: np.ndarray) -> np.ndarray:
    diff = img - colour
    return np.sqrt(np.einsum("...c,...c->...", diff, diff))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out


def _disk(r: float) -> np.ndarray:
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def order_clockwise(pts: np.ndarray) -> np.ndarray:
    """Clockwise on screen (y down), starting at the corner nearest the top-left."""
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = np.argmin(pts.sum(1))
    return np.roll(pts, -start, axis=0)


def _line_intersect(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def fit_quad(contour: np.ndarray, ppm: float) -> np.ndarray:
    """Quad from per-side line fits to the contour, seeded by the min-area rectangle."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    box = order_clockwise(cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float64))
    tol = max(1.5, 0.8 * ppm)
    lines = []
    for i in range(4):
        p0, p1 = box[i], box[(i + 1) % 4]
        L = np.linalg.norm(p1 - p0)
        t = (p1 - p0) / max(L, 1e-9)
        n = np.array([-t[1], t[0]])
        rel = pts - p0
        s = rel @ t / max(L, 1e-9)
        d = rel @ n
        sel = pts[(np.abs(d) < tol) & (s > 0.12) & (s < 0.88)]
        if len(sel) >= 8:
            vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            direction = np.array([vx, vy], np.float64)
            if direction @ t < 0:
                direction = -direction
            lines.append((np.array([x0, y0], np.float64), direction))
        else:
            lines.append((p0, t))
    quad = []
    for i in range(4):
        c = _line_intersect(*lines[i - 1], *lines[i])
        if c is None or np.linalg.norm(c - box[i]) > 2.5 * ppm:
            c = box[i]
        quad.append(c)
    return np.array(quad)


def _component_stats(mask: np.ndarray, ppm: float, formats: list[Format]):
    cnt = _largest_contour(mask)
    if cnt is None or len(cnt) < 5:
        return None
    area = float(np.count_nonzero(mask))
    (cx, cy), (w, h), _ = cv2.minAreaRect(cnt)
    rect_area = max(w * h, 1.0)
    fmt, err = match_frame(w / ppm, h / ppm, formats)
    return {"contour": cnt, "area": area, "rectangularity": min(1.0, area / rect_area),
            "w_mm": w / ppm, "h_mm": h / ppm, "format": fmt, "size_err": err}


def _is_good_single(st) -> bool:
    return st["rectangularity"] >= SINGLE_RECT_MIN and st["size_err"] <= SIZE_TOL


# --------------------------------------------------------------------------- splitting


def _split_by_erosion(mask, ppm, formats, min_frame_area):
    """Shrink until the blob falls apart into cores, then Voronoi-split around the cores."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_r = dist.max()
    r = 1.0 * ppm
    while r < max_r:
        core = (dist > r).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.04 * min_frame_area]
        if len(big) >= 2:
            seeds = np.full(mask.shape, 255, np.uint8)
            for i in big:
                seeds[lab == i] = 0
            _, labels = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_CCOMP)
            parts = []
            for v in np.unique(labels[mask > 0]):
                part = ((labels == v) & (mask > 0)).astype(np.uint8)
                part = cv2.morphologyEx(part, cv2.MORPH_OPEN, _disk(0.5 * ppm))
                st = _component_stats(part, ppm, formats)
                if st is None:
                    return None
                parts.append((part, st))
            return parts
        r += 0.75 * ppm
    return None


def _contour_corners(mask, ppm):
    """Convex ~90 degree corners of the blob outline: (corner, u1, u2, len1, len2)."""
    out = []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in cnts:
        if cv2.contourArea(cnt) < (20 * ppm) ** 2:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float32)
        poly = cv2.approxPolyDP(cnt, 0.8 * ppm, True).reshape(-1, 2).astype(np.float64)
        n = len(poly)
        segs = []
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            L = np.linalg.norm(b - a)
            if L < 8 * ppm:
                continue
            t = (b - a) / L
            nrm = np.array([-t[1], t[0]])
            rel = pts - a
            s, d = rel @ t / L, rel @ nrm
            sel = pts[(np.abs(d) < 1.5) & (s > 0.05) & (s < 0.95)]
            if len(sel) >= 6:
                vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                dvec = np.array([vx, vy])
                if dvec @ t < 0:
                    dvec = -dvec
                segs.append((i, np.array([x0, y0]), dvec, a, b))
            else:
                segs.append((i, a, t, a, b))
        m = len(segs)
        for j in range(m):
            i1, p1, d1, a1, b1 = segs[j]
            i2, p2, d2, a2, b2 = segs[(j + 1) % m]
            gap = (i2 - i1 - 1) % n
            if m < 2 or gap > 2:
                continue
            if abs(d1 @ d2) > 0.26:
                continue
            c = _line_intersect(p1, d1, p2, d2)
            if c is None or np.linalg.norm(c - b1) > 5 * ppm or np.linalg.norm(c - a2) > 5 * ppm:
                continue
            u1 = -d1  # from corner back along the incoming edge
            u2 = d2  # from corner along the outgoing edge
            probe = (c + (u1 + u2) * 2 * ppm).astype(int)
            if not (0 <= probe[0] < mask.shape[1] and 0 <= probe[1] < mask.shape[0]):
                continue
            if not mask[probe[1], probe[0]]:
                continue  # concave corner
            out.append((c, u1, u2, np.linalg.norm(a1 - b1), np.linalg.norm(b2 - a2)))
    return out


def _perimeter_support(q, edge_dist, ppm):
    """Fraction of the rectangle outline lying on the blob's outer boundary."""
    pts = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = max(2, int(np.linalg.norm(b - a) / 2))
        pts.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a))
    pts = np.round(np.concatenate(pts)).astype(int)
    h, w = edge_dist.shape
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    d = np.full(len(pts), np.inf)
    d[ok] = edge_dist[pts[ok, 1], pts[ok, 0]]
    return float(np.mean(d < 1.0 * ppm))


_GRID = np.stack(np.meshgrid(np.linspace(0.01, 0.99, 40), np.linspace(0.01, 0.99, 40)), -1).reshape(-1, 2)


def _inside_fraction(q, mask):
    """Fraction of the rectangle q (corner, +A, +A+B, +B) covered by the mask (sampled)."""
    pts = q[0] + _GRID[:, :1] * (q[1] - q[0]) + _GRID[:, 1:] * (q[3] - q[0])
    pts = np.round(pts).astype(int)
    h, w = mask.shape
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    hit = np.zeros(len(pts), bool)
    hit[ok] = mask[pts[ok, 1], pts[ok, 0]] > 0
    return float(hit.mean())


def _rect_hypotheses(mask, ppm, formats):
    hyps = []
    boundary = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    edge_dist = cv2.distanceTransform((1 - boundary).astype(np.uint8), cv2.DIST_L2, 3)
    for c, u1, u2, l1, l2 in _contour_corners(mask, ppm):
        for base, other in ((u1, u2), (u2, u1)):
            perp = other - (other @ base) * base
            perp /= np.linalg.norm(perp)
            for f in formats:
                for a, b in ((f.frame_w, f.frame_h), (f.frame_h, f.frame_w)):
                    A, B = a * ppm, b * ppm
                    q = np.array([c, c + base * A, c + base * A + perp * B, c + perp * B])
                    inside = _inside_fraction(q, mask)
                    if inside >= 0.95:
                        support = _perimeter_support(q, edge_dist, ppm)
                        hyps.append((round(support, 1), inside * A * B, q, f.key))
    # a true Polaroid has most of its outline on the blob boundary; prefer that, then size
    hyps.sort(key=lambda h: (-h[0], -h[1]))
    uniq = []
    for h in hyps:
        if all(np.abs(h[2].mean(0) - u[2].mean(0)).max() > 2 * ppm for u in uniq):
            uniq.append(h)
    return uniq


def _decompose(mask, ppm, formats, min_frame_area, depth, deadline):
    """Explain the blob as a set of format-sized rectangles. Returns (quads, leftover_px)."""
    area = int(np.count_nonzero(mask))
    if area < 0.25 * min_frame_area or depth > 7 or time.monotonic() > deadline:
        return [], area
    best = ([], area)
    for _, _, q, _ in _rect_hypotheses(mask, ppm, formats)[:5]:
        R = np.zeros_like(mask)
        cv2.fillConvexPoly(R, np.round(q).astype(np.int32), 1)
        rest = mask & (1 - R)
        rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, _disk(1.2 * ppm))
        sub, left = _decompose(rest, ppm, formats, min_frame_area, depth + 1, deadline)
        if left < best[1] or (left == best[1] and len(sub) + 1 < len(best[0])):
            best = ([q] + sub, left)
        if best[1] < 0.03 * area:
            break
    return best


# --------------------------------------------------------------------------- main entry


def find_candidates(small: np.ndarray, ppm: float, formats: list[Format], background: str,
                    sensitivity: float = 1.0):
    """Detect Polaroid candidates. Returns (candidates, Background, debug dict)."""
    blurred = cv2.GaussianBlur(small, (0, 0), 0.8)
    bg = estimate_background(blurred, background)
    D = colour_distance(blurred, bg.colour)
    t_low = max(12.0, 5.0 * bg.sigma) / sensitivity
    mask = (D > t_low).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = fill_holes(mask)

    min_frame_area = min(f.frame_w * f.frame_h for f in formats) * ppm ** 2
    H, W = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []  # (mask_crop, x0, y0)
    ignored = 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 0.3 * min_frame_area:
            ignored += area > 0.05 * min_frame_area
            continue
        x, y, w, h = stats[i, :4]
        p = 4
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)
        cm = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        # seam re-threshold at half this blob's own frame contrast
        Dc = D[y0:y1, x0:x1]
        ring = cm & (1 - cv2.erode(cm, _disk(2 * ppm)))
        level = float(np.median(Dc[ring > 0])) if ring.any() else 0.0
        split_done = False
        # try thresholds from half the frame contrast downwards; a threshold is only
        # accepted if the pieces still cover the blob (a low-contrast frame must not vanish)
        blob_area = float(np.count_nonzero(cm))
        for t_seam in np.geomspace(max(t_low * 1.2, 0.5 * level), t_low * 1.2, 5) if 0.5 * level > 1.2 * t_low else []:
            m2 = ((Dc > t_seam) & (cm > 0)).astype(np.uint8)
            m2 = fill_holes(cv2.morphologyEx(m2, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(m2, connectivity=8)
            subs = [j for j in range(1, n2) if st2[j, cv2.CC_STAT_AREA] >= 0.3 * min_frame_area]
            if len(subs) < 2:
                break  # lower thresholds only merge more
            covered = sum(st2[j, cv2.CC_STAT_AREA] for j in subs) / blob_area
            if covered >= 0.95:
                for j in subs:
                    blobs.append(((lab2 == j).astype(np.uint8), x0, y0, ["seam"]))
                split_done = True
                break
        if not split_done:
            blobs.append((cm, x0, y0, []))

    cands: list[Candidate] = []
    for cm, x0, y0, extra in blobs:
        cands.extend(classify_blob(cm, x0, y0, ppm, formats, min_frame_area, extra, (W, H)))
    debug = {"mask": mask, "distance": D, "threshold": t_low, "ignored_small": int(ignored)}
    return cands, bg, debug


def _touches_edge(quad, shape_wh, ppm):
    W, H = shape_wh
    m = 0.6 * ppm
    return bool((quad[:, 0] < m).any() or (quad[:, 1] < m).any() or
                (quad[:, 0] > W - 1 - m).any() or (quad[:, 1] > H - 1 - m).any())


def _make_candidate(st, cm_contour, x0, y0, ppm, flags, shape_wh, quad=None):
    if quad is None:
        quad = fit_quad(cm_contour, ppm)
    quad = quad + [x0, y0]
    flags = list(flags)
    if _touches_edge(quad, shape_wh, ppm):
        flags.append("partial")
    fmt = st["format"] if st else None
    return Candidate(order_clockwise(quad), flags, fmt.key if fmt else None,
                     st["size_err"] if st else 1.0, st["rectangularity"] if st else 0.0,
                     cm_contour + [x0, y0] if cm_contour is not None else None)


def classify_blob(cm, x0, y0, ppm, formats, min_frame_area, extra_flags, shape_wh):
    st = _component_stats(cm, ppm, formats)
    if st is None:
        return []
    if _is_good_single(st):
        return [_make_candidate(st, st["contour"], x0, y0, ppm, extra_flags, shape_wh)]

    if st["area"] >= 1.5 * min_frame_area:
        # (a) erosion split - data driven, works for unknown sizes
        parts = _split_by_erosion(cm, ppm, formats, min_frame_area)
        if parts and all(_is_good_single(p[1]) for p in parts):
            return [_make_candidate(p[1], p[1]["contour"], x0, y0, ppm, extra_flags + ["split"], shape_wh)
                    for p in parts]
        # (b) format-prior rectangle decomposition - handles flush, aligned contact
        quads, left = _decompose(cm, ppm, formats, min_frame_area, 0, time.monotonic() + 8.0)
        if len(quads) >= 2 and left < 0.06 * st["area"]:
            out = []
            for q in quads:
                R = np.zeros_like(cm)
                cv2.fillConvexPoly(R, np.round(q).astype(np.int32), 1)
                pst = _component_stats(R & cm, ppm, formats)
                out.append(_make_candidate(pst, None, x0, y0, ppm, extra_flags + ["split"],
                                           shape_wh, quad=np.asarray(q, np.float64)))
            return out

    flags = list(extra_flags)
    if st["size_err"] > SIZE_TOL:
        img_fmt, img_err = match_image_area(st["w_mm"], st["h_mm"], formats)
        flags.append("frame_not_visible" if img_err <= 0.05 else "odd_size")
        if st["area"] >= 1.5 * min_frame_area:
            flags.append("merged")
    if st["rectangularity"] < SINGLE_RECT_MIN:
        flags.append("irregular")
    return [_make_candidate(st, st["contour"], x0, y0, ppm, flags, shape_wh)]
