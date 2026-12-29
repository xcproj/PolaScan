"""Find a white frame on a white background (no black paper) by growing outward from its photo.

On the white lid a white frame barely differs in colour from the lid (about 10 levels, and the lid itself
drifts by more than that), so the detector sees only the photo. But every frame edge is a straight line
with a faint shadow or highlight from the scanner's one-sided lamp. So, for each side of the photo:

  * sample many profiles straight across the side, outward from the photo (detection only - the saved
    pixels are never touched), and take their median along the side. Paper texture and dust average
    out; a straight edge parallel to the side adds up. This is the "turn the contrast way up" view.
  * score every distance by the edge strength there, in units of that profile's own noise.
  * stop at a neighbouring photo (a big drop in brightness) - the frame edge comes before it.

Then, for each format whose picture size fits the photo, pick the pair of edges on each axis whose spacing
equals that format's frame size (88 x 107 mm for a Polaroid 600 / i-Type), since gaps between touching
prints and neighbouring frames make other edges. Which border is the thick one is left to the normal
orientation step, which measures it in the straightened FRAME crop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .formats import Format

STEP_MM = 0.05  # profile resolution
D_MIN_MM = 1.5  # nearest a frame edge can be to the photo edge
# Edge strength is a brightness step in levels (of 255), scaled so a 12-level step or more scores 1.0:
# frame -> lit gap is ~10 levels, frame -> shadow 100+, paper texture and lamp drift stay under ~3.
FULL_STEP = 12.0
STRONG_Z = 0.5  # a 6-level step: an edge was found
NO_EDGE_Z = 0.25  # under 3 levels: no edge at all (e.g. the side lies past the end of the glass)
EDGE_NEAR_GLASS_Z = 1.0  # the lamp fades over the last mm of the glass: only a full step counts there


@dataclass
class GrowResult:
    quad: np.ndarray  # frame corners, full-res px, clockwise from top-left
    format: Format
    flags: list[str] = field(default_factory=list)
    side_z: list[float] = field(default_factory=list)  # edge strength per side (top, right, bottom, left)
    score: float = 0.0
    margin: float = 0.0  # best score minus the best other reading's


def _sides(q):
    """(start, unit along, unit outward normal, length) for top, right, bottom, left of a clockwise quad."""
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        e = b - a
        L = float(np.linalg.norm(e))
        u = e / L
        out.append((a, u, np.array([u[1], -u[0]]), L))
    return out


def _profile(image, a, u, n, L, ppm, d_max_mm):
    """Luminance profile across one side, from D_MIN_MM to d_max_mm outward: the trimmed mean of ~100+ lines
    along the side (the middle half of the values, so writing or dust on the border doesn't count), the noise
    of that mean, and where it is inside the scan."""
    h, w = image.shape[:2]
    ts = np.linspace(0.15, 0.85, max(24, int(L / ppm / 0.5))) * L  # every ~0.5 mm along the middle 70 %
    ds = np.arange(D_MIN_MM, d_max_mm, STEP_MM) * ppm
    px = a[0] + ts[:, None] * u[0] + ds[None, :] * n[0]
    py = a[1] + ts[:, None] * u[1] + ds[None, :] * n[1]
    inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    s = cv2.remap(image, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
    lum = s.astype(np.float32).mean(axis=2) if s.ndim == 3 else s.astype(np.float32)
    if image.dtype == np.uint16:
        lum /= 257.0
    srt = np.sort(lum, axis=0)
    k = len(ts) // 4
    mid = srt[k:len(ts) - k]
    prof = mid.mean(axis=0)
    spread = 1.4826 * np.median(np.abs(lum - np.median(lum, axis=0)), axis=0)
    sigma = max(0.05, float(np.median(spread)) / np.sqrt(len(mid)))
    valid = inside.mean(axis=0) > 0.9
    return prof, sigma, valid


def _edge_z(prof, sigma, valid, ppm):
    """How strongly the brightness leaves the plateau it was on at each distance (a frame edge, whatever lies
    beyond it: lid, gap, shadow or highlight), 0..1. Zeroed past a neighbouring photo (a long dark run -
    shadow lines are thin) or the end of the scan. Returns (strength, where it stopped, whether that was the
    scan edge, the raw step in levels)."""
    nb, na = int(0.75 / STEP_MM), max(1, int(0.25 / STEP_MM))
    c = np.concatenate([[0.0], np.cumsum(prof, dtype=np.float64)])
    i = np.arange(len(prof))
    lo, hi = np.maximum(0, i - nb), np.minimum(len(prof), i + na)
    before = (c[i] - c[lo]) / np.maximum(1, i - lo)
    after = (c[hi] - c[i]) / np.maximum(1, hi - i)
    step = np.abs(after - before)
    step[:nb // 2] = 0.0  # no plateau to compare with yet
    z = np.clip(step / FULL_STEP, 0.0, 1.0)
    frame_level = float(np.median(prof[:max(1, int(1.0 / STEP_MM))]))
    stop = len(prof)
    dark = prof < frame_level - 60
    run = int(1.5 / STEP_MM)
    for j in range(len(prof) - run):
        if dark[j] and dark[j:j + run].all():
            stop = j
            break
    at_scan_edge = False
    if not valid.all() and int(np.argmin(valid)) < stop:
        stop, at_scan_edge = int(np.argmin(valid)), True
        # the scanner's brightness falls off over the last couple of mm of the glass: only a real,
        # strong edge counts there
        near = max(0, stop - int(3.0 / STEP_MM))
        z[near:stop][z[near:stop] < EDGE_NEAR_GLASS_Z] = 0.0
    z[stop:] = 0.0
    return z, stop, at_scan_edge, step


def _missed_photo(zA, zB, pA, pB, missing_mm):
    """The photo outline is `missing_mm` short on this axis: a bright part of the picture (sky, a lamp) was
    taken for frame. Its real edge is a clear brightness step about that far out on one of the two sides;
    look for the frame edge only beyond it. Returns copies of (zA, zB)."""
    zA, zB = zA.copy(), zB.copy()
    if missing_mm < 1.5:
        return zA, zB
    best = None
    w = int(0.5 / STEP_MM)
    for z, p in ((zA, pA), (zB, pB)):
        lo = int((missing_mm - 2.0 - D_MIN_MM) / STEP_MM)
        hi = int((missing_mm + 2.0 - D_MIN_MM) / STEP_MM)
        for j in range(max(w, lo), min(len(p) - w, hi)):
            jump = abs(float(p[j:j + w].mean() - p[j - w:j].mean()))
            if jump > 8 and (best is None or jump > best[0]):
                best = (jump, z, j)
    if best is not None:
        _, z, j = best
        z[:min(len(z), j + int(D_MIN_MM / STEP_MM))] = 0.0
    return zA, zB


STEP_LEVELS = 6.0  # a frame edge changes the brightness by >= 6 levels (lit gap ~10, shadow 100+, texture < 2)


def _innermost_edge(prof, i, back_mm=2.0, fwd_mm=0.3):
    """The frame edge is the innermost place, near index i, where the brightness leaves the frame's plateau
    by STEP_LEVELS and stays off it: beyond the edge there may be a lit gap, the neighbour's shadow (a much
    bigger step) and the neighbour's frame. Measured in brightness levels, not noise units, so the paper
    texture of the frame never counts. Returns a fractional index."""
    nb, na = int(0.75 / STEP_MM), max(1, int(0.25 / STEP_MM))
    lo = max(nb, i - int(back_mm / STEP_MM))
    hi = min(len(prof) - na, i + int(fwd_mm / STEP_MM) + 1)
    if lo >= hi:
        return float(i)
    c = np.concatenate([[0.0], np.cumsum(prof, dtype=np.float64)])
    j = np.arange(lo, hi)
    step = np.abs((c[j + na] - c[j]) / na - (c[j] - c[j - nb]) / nb)
    over = np.nonzero(step >= STEP_LEVELS)[0]
    if not len(over):
        return float(i)
    k0 = over[0]
    k1 = min(len(step), k0 + na + 1)  # the step response peaks right at the edge
    k = k0 + int(np.argmax(step[k0:k1]))
    if 0 < k < len(step) - 1:
        a, b, cc = step[k - 1], step[k], step[k + 1]
        den = a - 2 * b + cc
        off = 0.5 * (a - cc) / den if abs(den) > 1e-9 else 0.0
        return lo + k + float(np.clip(off, -0.5, 0.5))
    return float(lo + k)


def _pair(zA, zB, span_mm, lo_mm, hi_mm, tol_mm=1.0):
    """Best (dA, dB) with dA + dB = span (within tol), both in [lo, hi]. Returns (score, dA, dB) in mm."""
    best = (-1.0, None, None)
    k = int(tol_mm / STEP_MM)
    for ia in range(int((lo_mm - D_MIN_MM) / STEP_MM), int((hi_mm - D_MIN_MM) / STEP_MM)):
        if ia < 0 or ia >= len(zA):
            continue
        dA = D_MIN_MM + ia * STEP_MM
        dB = span_mm - dA
        if not (lo_mm <= dB <= hi_mm):
            continue
        ib = int(round((dB - D_MIN_MM) / STEP_MM))
        j0, j1 = max(0, ib - k), min(len(zB), ib + k + 1)
        if j0 >= j1:
            continue
        jb = j0 + int(np.argmax(zB[j0:j1]))
        s = float(zA[ia] + zB[jb])
        if s > best[0]:
            best = (s, ia, jb)
    s, ia, jb = best
    if ia is not None:  # a side with no edge at all (e.g. off the glass) is placed from the frame size
        if zA[ia] < NO_EDGE_Z <= zB[jb]:
            ia = int(round((span_mm - (D_MIN_MM + jb * STEP_MM) - D_MIN_MM) / STEP_MM))
        elif zB[jb] < NO_EDGE_Z <= zA[ia]:
            jb = int(round((span_mm - (D_MIN_MM + ia * STEP_MM) - D_MIN_MM) / STEP_MM))
    return s, ia, jb


def _fit_side(image, a, u, n, L, ppm, d_mm, segments=7):
    """Measure the edge near d_mm in short segments along the side and fit a line through them, so the frame
    edge gets its own angle instead of inheriting the rough photo outline's. Returns (point, direction)."""
    pts = []
    for k in range(segments):
        t0, t1 = 0.08 + 0.84 * k / segments, 0.08 + 0.84 * (k + 1) / segments
        aa = a + u * (t0 * L)
        prof, sigma, valid = _profile_window(image, aa, u, n, (t1 - t0) * L, ppm, d_mm - 1.8, d_mm + 1.0)
        if prof is None:
            continue
        c = int(round(1.8 / STEP_MM))
        j = _innermost_edge(prof, c, back_mm=0.5, fwd_mm=0.5)
        if j == float(c) and not _has_step(prof, c):
            continue
        dd = (d_mm - 1.8) + j * STEP_MM
        pts.append(aa + u * ((t1 - t0) * L / 2) + n * dd * ppm)
    if len(pts) < 3:
        return _line_offset(a, u, n, d_mm * ppm)
    P = np.array(pts)
    for _ in range(2):  # least squares, then drop points > 0.25 mm off and refit
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c)
        dvec = vt[0] if np.dot(vt[0], u) > 0 else -vt[0]
        nrm = np.array([dvec[1], -dvec[0]])
        res = np.abs((P - c) @ nrm)
        keep = res < 0.25 * ppm
        if keep.all() or keep.sum() < 3:
            break
        P = P[keep]
    return c, dvec


def _has_step(prof, i):
    nb, na = int(0.75 / STEP_MM), max(1, int(0.25 / STEP_MM))
    if i < nb or i + na > len(prof):
        return False
    return abs(prof[i:i + na].mean() - prof[i - nb:i].mean()) >= STEP_LEVELS


def _profile_window(image, a, u, n, length, ppm, d0_mm, d1_mm):
    """Like _profile but over a short stretch of the side and a small distance window (sub-step aligned)."""
    if length < 2 * ppm:
        return None, None, None
    h, w = image.shape[:2]
    ts = np.linspace(0, length, max(8, int(length / ppm / 0.25)))
    ds = (d0_mm + np.arange(0, d1_mm - d0_mm, STEP_MM)) * ppm
    px = a[0] + ts[:, None] * u[0] + ds[None, :] * n[0]
    py = a[1] + ts[:, None] * u[1] + ds[None, :] * n[1]
    inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    smp = cv2.remap(image, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    lum = smp.astype(np.float32).mean(axis=2) if smp.ndim == 3 else smp.astype(np.float32)
    if image.dtype == np.uint16:
        lum /= 257.0
    srt = np.sort(lum, axis=0)
    k = len(ts) // 4
    mid = srt[k:len(ts) - k]
    spread = 1.4826 * np.median(np.abs(lum - np.median(lum, axis=0)), axis=0)
    sigma = max(0.05, float(np.median(spread)) / np.sqrt(len(mid)))
    return mid.mean(axis=0), sigma, inside.mean(axis=0) > 0.9


def _line_offset(a, u, n, d):
    return a + n * d, u


def _intersect(p1, u1, p2, u2):
    A = np.array([u1, -u2]).T
    t = np.linalg.solve(A, p2 - p1)
    return p1 + u1 * t[0]


def frame_from_photo(image, ppm: float, photo_quad, formats: list[Format], photo_tol=0.15) -> GrowResult | None:
    """Grow a photo outline (full-res px) to its frame. None if no format reading has clear edges."""
    q = np.asarray(photo_quad, np.float64)
    sides = _sides(q)
    pw = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2 / ppm  # photo extent along top/bottom
    ph = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2 / ppm
    fits = [f for f in formats if min(max(abs(pw / f.image_w - 1), abs(ph / f.image_h - 1)),
                                      max(abs(pw / f.image_h - 1), abs(ph / f.image_w - 1))) < photo_tol]
    if not fits:
        return None
    d_max = max(max(f.frame_w, f.frame_h) - min(f.image_w, f.image_h) for f in fits) + 2.0
    zs, stops, profs, raws = [], [], [], []
    for a, u, n, L in sides:
        prof, sigma, valid = _profile(image, a, u, n, L, ppm, d_max)
        z, stop, at_edge, raw = _edge_z(prof, sigma, valid, ppm)
        zs.append(z)
        raws.append(raw)
        stops.append((stop, at_edge))
        profs.append(prof)
    readings = []
    for f in fits:
        b = f.borders()
        lo = min(b.values()) - 1.5
        hi = max(b.values()) + 12.0  # a bright part of the photo may have been missed
        for (fw, fh), (iw, ih) in ((((f.frame_w, f.frame_h), (f.image_w, f.image_h))),
                                   (((f.frame_h, f.frame_w), (f.image_h, f.image_w)))):
            zl, zr = _missed_photo(zs[3], zs[1], profs[3], profs[1], iw - pw)
            zt, zb = _missed_photo(zs[0], zs[2], profs[0], profs[2], ih - ph)
            sx = _pair(zl, zr, fw - pw, lo, hi)  # left, right
            sy = _pair(zt, zb, fh - ph, lo, hi)  # top, bottom
            if sx[1] is None or sy[1] is None:
                continue
            readings.append((sx[0] + sy[0], f, sx, sy, (zt, zr, zb, zl), (fw, fh)))
    if not readings:
        return None
    readings.sort(key=lambda r: -r[0])
    score, f, sx, sy, zs, (fw, fh) = readings[0]
    margin = score - (readings[1][0] if len(readings) > 1 else 0.0)
    idx = {3: sx[1], 1: sx[2], 0: sy[1], 2: sy[2]}
    d_mm, side_z = [0.0] * 4, [0.0] * 4
    beyond = []
    for s, i in idx.items():
        if 0 <= i < len(zs[s]):
            side_z[s] = float(zs[s][i])
        stop, at_edge = stops[s]
        if side_z[s] < NO_EDGE_Z and at_edge and i >= stop - int(1.0 / STEP_MM):
            beyond.append(s)  # this frame edge lies past the end of the glass
            d_mm[s] = D_MIN_MM + i * STEP_MM
        elif side_z[s] >= NO_EDGE_Z:
            d_mm[s] = D_MIN_MM + _innermost_edge(profs[s], i) * STEP_MM
        else:
            d_mm[s] = D_MIN_MM + i * STEP_MM
    lines = [None] * 4
    for s, (a, u, n, L) in enumerate(sides):
        if side_z[s] >= NO_EDGE_Z and s not in beyond:
            lines[s] = _fit_side(image, a, u, n, L, ppm, d_mm[s])
    for s, (a, u, n, L) in enumerate(sides):
        if lines[s] is None:
            o = (s + 2) % 4
            if lines[o] is not None:  # a rectangle: parallel to the opposite edge, one frame size away
                p0, uo = lines[o]
                span = (fh if s in (0, 2) else fw) * ppm
                no = np.array([uo[1], -uo[0]])  # the opposite side's outward normal
                lines[s] = (p0 - no * span, -uo)
            else:
                lines[s] = _line_offset(a, u, n, d_mm[s] * ppm)
    corners = [_intersect(*lines[(s - 1) % 4], *lines[s]) for s in range(4)]  # corner s = side s-1 x side s
    flags = []
    found = sum(z >= STRONG_Z for z in side_z)
    if found + len(beyond) < 4:
        flags.append("weak_edge")
    if found + len(beyond) < 3 or found < 2:
        flags.append("frame_estimated")
    h, w = image.shape[:2]
    cq = np.array(corners)
    if beyond or (cq < -0.5).any() or (cq[:, 0] > w - 0.5).any() or (cq[:, 1] > h - 0.5).any():
        flags.append("partial")  # the scanner never saw that strip: crop to what was scanned
        cq[:, 0] = np.clip(cq[:, 0], 0, w - 1)
        cq[:, 1] = np.clip(cq[:, 1], 0, h - 1)
    return GrowResult(cq, f, flags, side_z, float(score), float(margin))
