"""Dust and fibres on the prints: small, sharp, light specks that aren't part of the picture.

Dust lies on the print surface, in the scanner's focus, so its edges are crisp, while everything in a
Polaroid picture is soft (instant-film optics and the diffusion layer). A speck is removed only if it is
  * small and light against what is right around it, and well above the local grain,
  * sharp-edged (soft highlights, bokeh and lights in the picture are not),
  * not on a dark area right beside a light: sparks and stars next to fire or lamps look just like dust.
It is filled from its own edges, like a spot-healing brush - no new detail is invented.

Specks are found on the PHOTO crop, stored as outlines in scan pixels (so `reprocess` and review edits
apply exactly the same fix) and filled in both the FRAME and the PHOTO crop.
"""

from __future__ import annotations

import cv2
import numpy as np

from .crop import homography

REF_PPM = 1200 / 25.4  # the thresholds below were tuned on 1200 dpi scans

SEED = 0.06  # a speck's core is >= ~15 levels (8 bit) above its surroundings...
SEED_SIGMA = 5.0  # ...and well above the grain
GROW = 0.03
GROW_SIGMA = 3.0
MIN_EDGE = 0.33  # steepest edge / height; dust ~0.35-0.6, picture highlights ~0.2-0.3
MIN_CONTRAST = 6.0  # height / variation of the surroundings
NEAR_BRIGHT = 0.5  # a speck on a dark area with something this bright (not counting specks) within
NEAR_MM = 1.0  # NEAR_MM may be a spark or a star beside a light: left alone
MIN_WHITE = 0.9  # dust mixes the colour under it towards white (cosine)
MAX_WIDTH_MM = 0.25  # fibres can be long, but they are thin
MAX_EXTENT_MM = 5.0


def _px(mm_at_ref: float, ppm: float, odd=False) -> int:
    v = max(1, int(round(mm_at_ref * ppm / REF_PPM)))
    return v | 1 if odd else v


def _float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)


def find(photo: np.ndarray, ppm: float) -> np.ndarray:
    """uint8 mask (photo crop px) of the dust specks to fill, already grown to cover their soft rim."""
    f = _float(photo)
    g = f.mean(2) if f.ndim == 3 else f
    g8 = np.clip(g * 255 + 0.5, 0, 255).astype(np.uint8)
    bg = cv2.medianBlur(g8, min(255, _px(31, ppm, odd=True))).astype(np.float32) / 255
    r = g - bg
    sig = cv2.blur(np.abs(r), (_px(61, ppm),) * 2) * 1.25 + 1e-3
    seed = (r > SEED) & (r > SEED_SIGMA * sig)
    grow = ((r > GROW) & (r > GROW_SIGMA * sig)).astype(np.uint8)
    core = cv2.dilate(seed.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) & grow
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(core, np.ones((5, 5), np.uint8)), connectivity=8)
    near = int(round(2 * NEAR_MM * ppm)) | 1
    bright_near = cv2.dilate(bg, np.ones((near, near), np.uint8)) > NEAR_BRIGHT
    gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8

    H, W = g.shape
    margin = _px(8, ppm)
    pad = _px(14, ppm)
    k_rim, k_gap, k_ring = (np.ones((s, s), np.uint8) for s in (_px(5, ppm, True), _px(9, ppm, True),
                                                                   _px(21, ppm, True)))
    max_extent = MAX_EXTENT_MM * ppm
    out = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if max(w, h) > max_extent or x < margin or y < margin or x + w > W - margin or y + h > H - margin:
            continue
        X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        m = (lab[Y0:Y1, X0:X1] == i) & (core[Y0:Y1, X0:X1] > 0)
        if m.sum() < 3 or not seed[Y0:Y1, X0:X1][m].any():
            continue
        m8 = m.astype(np.uint8)
        width = 2 * float(cv2.distanceTransform(m8, cv2.DIST_L2, 3).max())
        if width > MAX_WIDTH_MM * ppm:
            continue
        rim = cv2.dilate(m8, k_rim) > 0
        ann = (cv2.dilate(m8, k_ring) > 0) & ~(cv2.dilate(m8, k_gap) > 0)
        if ann.sum() < 10:
            continue
        gg = g[Y0:Y1, X0:X1]
        height = float(np.percentile(r[Y0:Y1, X0:X1][m], 90))
        contrast = height / max(float(gg[ann].std()), 1e-3)
        edge = float(np.percentile(gm[Y0:Y1, X0:X1][rim], 90)) / max(height, 1e-3)
        if edge < MIN_EDGE or contrast < MIN_CONTRAST:
            continue
        if float(np.median(gg[ann])) < NEAR_BRIGHT and bright_near[Y0:Y1, X0:X1][m].any():
            continue
        if f.ndim == 3:
            ff = f[Y0:Y1, X0:X1]
            under = np.median(ff[ann], axis=0)
            d = np.percentile(ff[m], 90, axis=0) - under
            to_white = 1 - under
            if float(d @ to_white) < MIN_WHITE * float(np.linalg.norm(d) * np.linalg.norm(to_white)):
                continue
        out[Y0:Y1, X0:X1] |= m8
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_px(7, ppm, True),) * 2))


def outlines(mask: np.ndarray, quad: np.ndarray) -> list[np.ndarray]:
    """Outlines of the mask's specks in scan px (the crop was warped from `quad`)."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    Hinv = np.linalg.inv(homography(quad, mask.shape[1], mask.shape[0]))
    return [cv2.perspectiveTransform(c.reshape(-1, 1, 2).astype(np.float64), Hinv).reshape(-1, 2) for c in cs]


def _rasterise(spots: list[np.ndarray], quad: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    Hm = homography(quad, w, h)
    mask = np.zeros((h, w), np.uint8)
    polys = [np.round(cv2.perspectiveTransform(np.asarray(p, np.float64).reshape(-1, 1, 2), Hm)).astype(np.int32)
             for p in spots]
    cv2.fillPoly(mask, polys, 1)
    cv2.polylines(mask, polys, True, 1, 2)  # include the outline itself (and Lanczos' 1 px of ringing)
    return mask


def _fill(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill the masked pixels from their surroundings (Telea's fast-marching inpainting)."""
    if img.dtype == np.uint8:
        return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    out = img.copy()  # 16 bit: same algorithm on the high and the low byte would not be smooth, so
    f = img.astype(np.float32)  # diffuse inwards from the edge instead (normalised convolution)
    known = (mask == 0).astype(np.float32)
    acc = f * (known[..., None] if f.ndim == 3 else known)
    wsum = known.copy()
    for s in (1, 2, 4, 8, 16):
        a = cv2.GaussianBlur(acc, (0, 0), s)
        wv = cv2.GaussianBlur(wsum, (0, 0), s)
        ok = (wv > 1e-3) & (mask > 0)
        est = a / np.maximum(wv, 1e-6)[..., None] if f.ndim == 3 else a / np.maximum(wv, 1e-6)
        out[ok] = np.clip(np.rint(est[ok]), 0, 65535).astype(out.dtype)
        if ok.sum() == (mask > 0).sum():
            break
    return out


def apply(img: np.ndarray, quad: np.ndarray, spots: list[np.ndarray]):
    """Crop `img` (warped from `quad`) with the spots filled, plus the original pixels that changed, as
    [(y, x, patch)] so the untouched crop can be rebuilt."""
    if not spots:
        return img, []
    mask = _rasterise(spots, quad, (img.shape[1], img.shape[0]))
    out = _fill(img, mask)
    undo = []
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    for x, y, w, h, _ in st[1:n]:
        undo.append((int(y), int(x), img[y:y + h, x:x + w].copy()))
    return out, undo


def restore(img: np.ndarray, undo) -> np.ndarray:
    """The crop as it was before dust removal."""
    out = img.copy()
    for y, x, patch in undo:
        out[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
    return out


def to_json(spots: list[np.ndarray]) -> list:
    return [np.round(p, 1).tolist() for p in spots]


def from_json(data) -> list[np.ndarray]:
    return [np.asarray(p, np.float64) for p in data or []]
