"""Find every print by fitting a rigid, exact-size model of the format to the scan.

All prints of one film have the same size, so instead of measuring each outline and warping whatever came
out, a print is a pose (centre, angle) of a fixed model: the frame rectangle plus the picture area at its
nominal place. That has three unknowns instead of eight, so a missing or faint edge (white frame on the white
lid, a print running off the glass, writing on the border, two prints touching) can't bend the result - and
every crop of a format comes out at exactly the same pixel size.

  1. Seeds: the picture areas. Everything that isn't frame/lid white, opened by ~1 mm so pen writing and
     the thin shadow lines between prints drop out. Picture areas are >= ~10 mm apart, so they never merge.
     Leftover print-coloured areas with no picture (e.g. a blank or very pale photo) seed too.
  2. Coarse pose: for each seed, every format and the four ways the print can lie, search centre and angle
     for the pose whose model edges (frame + picture) sit on the strongest brightness edges, coarse to fine.
  3. Frame: at full resolution, the edge of each frame side is located in ~10 segments (sub-pixel) and
     line-fitted. Per axis the model is centred between the two found sides, or placed from the one found
     (a side on the glass edge or touching another print may have none). The angle comes from the found
     sides. Two rounds.
  4. Picture: the same, inward from the border, for the four picture edges. The PHOTO crop is the nominal
     picture size (minus the inset), centred on what was found.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import detect
from .formats import Format, match_frame, match_image_area

CAP = 20.0  # brightness gradient (levels/mm) that counts as a full edge in the coarse search
MIN_STEP = 6.0  # a real edge changes the brightness by at least this many levels (of 255)


@dataclass
class Fit:
    format: Format
    centre: np.ndarray  # frame centre, full-res px
    theta: float  # radians; canonical +x (frame width, thick border at the bottom) -> scan
    photo_centre: np.ndarray  # canonical mm, relative to the frame centre
    photo_theta: float  # radians, relative to the frame
    score: float
    flags: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    # measured picture edges: (outward offset mm, angle rad) per side (top, right, bottom, left) relative to the
    # nominal picture area; None = a rigid nominal-size picture at photo_centre / photo_theta
    photo_lines: list | None = None
    # measured frame size (mm, canonical w x h) where both edges of an axis were found; prints of one film
    # differ by a few tenths of a mm, and cropping at the nominal size would take in lid or shadow
    frame_size: tuple | None = None

    def size_mm(self) -> tuple[float, float]:
        return self.frame_size or (self.format.frame_w, self.format.frame_h)

    def to_scan(self, uv_mm: np.ndarray, ppm: float) -> np.ndarray:
        c, s = math.cos(self.theta), math.sin(self.theta)
        R = np.array([[c, -s], [s, c]])
        return self.centre + (np.asarray(uv_mm, np.float64) @ R.T) * ppm

    def frame_quad(self, ppm: float) -> np.ndarray:
        """Oriented TL, TR, BR, BL (thick border at the bottom) in full-res px."""
        return self.to_scan(_rect(*self.size_mm()), ppm)

    def photo_quad_mm(self, inset_mm: float) -> np.ndarray:
        """Oriented picture corners in canonical mm (relative to the frame centre), `inset_mm` inside."""
        f = self.format
        if self.photo_lines is None:
            c, s = math.cos(self.photo_theta), math.sin(self.photo_theta)
            return _rect(f.image_w - 2 * inset_mm, f.image_h - 2 * inset_mm) @ np.array([[c, -s], [s, c]]).T \
                + self.photo_centre
        pcx, pcy, pw, ph = _photo_box(f)
        q = _rect(pw, ph, pcx, pcy)
        lines = []
        for s, (off, ang) in enumerate(self.photo_lines):
            a, b = q[s], q[(s + 1) % 4]
            u = (b - a) / np.linalg.norm(b - a)
            n = np.array([u[1], -u[0]])
            lines.append(((a + b) / 2 + n * (off - inset_mm), u + n * math.tan(ang)))
        return np.array([_intersect(*lines[i - 1], *lines[i]) for i in range(4)])

    def photo_quad(self, ppm: float, inset_px: float) -> np.ndarray:
        return self.to_scan(self.photo_quad_mm(inset_px / ppm), ppm)


def output_size(fmt: Format, ppm: float, inset_px: float = 0.0, photo: bool = False) -> tuple[int, int]:
    """Pixel size of every FRAME (or PHOTO) crop of this format."""
    if photo:
        return (int(round(fmt.image_w * ppm - 2 * inset_px)), int(round(fmt.image_h * ppm - 2 * inset_px)))
    return int(round(fmt.frame_w * ppm)), int(round(fmt.frame_h * ppm))


def _rect(w, h, cx=0.0, cy=0.0):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float64)


def _intersect(p1, u1, p2, u2):
    t = np.linalg.solve(np.array([u1, -u2]).T, p2 - p1)
    return p1 + u1 * t[0]


def _photo_box(f: Format):
    """Nominal picture area in canonical mm relative to the frame centre: (cx, cy, w, h)."""
    return 0.0, -f.frame_h / 2 + f.image_top + f.image_h / 2, f.image_w, f.image_h


def _lum(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float32)
    if img.dtype == np.uint16:
        a *= 1.0 / 257.0
    return a[..., :3].mean(axis=2) if a.ndim == 3 else a


# --------------------------------------------------------------------------- coarse model search


class _Model:
    """Sample points on the model's edges (canonical mm) and their normals, frame and picture."""

    def __init__(self, f: Format, spacing=1.0):
        pts, nrm, grp = [], [], []
        pcx, pcy, pw, ph = _photo_box(f)
        for g, (cx, cy, w, h) in enumerate(((0.0, 0.0, f.frame_w, f.frame_h), (pcx, pcy, pw, ph))):
            q = _rect(w, h, cx, cy)
            for i in range(4):
                a, b = q[i], q[(i + 1) % 4]
                L = float(np.linalg.norm(b - a))
                n = max(4, int(L / spacing))
                t = np.linspace(0.06, 0.94, n)
                pts.append(a + t[:, None] * (b - a))
                d = (b - a) / L
                nrm.append(np.repeat([[d[1], -d[0]]], n, axis=0))
                grp.append(np.full(n, g))
        self.pts = np.concatenate(pts)
        self.nrm = np.concatenate(nrm)
        self.grp = np.concatenate(grp)
        self.wt = np.where(self.grp == 0, 0.5 / (self.grp == 0).sum(), 0.5 / (self.grp == 1).sum())


class _Gradients:
    """Brightness gradient (levels/mm) of the detection image at a few blur levels."""

    def __init__(self, lum_small: np.ndarray, ppm_s: float):
        self.ppm = ppm_s
        self.levels = {}
        for sig_mm in (0.25, 0.5, 1.0, 2.0):
            L = cv2.GaussianBlur(lum_small, (0, 0), max(0.6, sig_mm * ppm_s))
            gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) * (ppm_s / 8.0)
            gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) * (ppm_s / 8.0)
            self.levels[sig_mm] = (gx, gy)

    def score(self, model: _Model, centres: np.ndarray, thetas: np.ndarray, sig_mm: float) -> np.ndarray:
        """Edge support of the model at each pose (centres in detection px, Nx2; thetas N)."""
        gx, gy = self.levels[sig_mm]
        out = np.empty(len(thetas))
        cap = CAP * min(1.0, 0.25 / sig_mm) ** 0.5  # blurrier edges have lower peaks
        for s in range(0, len(thetas), 2048):
            c = np.cos(thetas[s:s + 2048])[:, None]
            si = np.sin(thetas[s:s + 2048])[:, None]
            px, py = model.pts[:, 0][None], model.pts[:, 1][None]
            X = (centres[s:s + 2048, 0:1] + (px * c - py * si) * self.ppm).astype(np.float32)
            Y = (centres[s:s + 2048, 1:2] + (px * si + py * c) * self.ppm).astype(np.float32)
            nx = model.nrm[:, 0][None] * c - model.nrm[:, 1][None] * si
            ny = model.nrm[:, 0][None] * si + model.nrm[:, 1][None] * c
            sx = cv2.remap(gx, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            sy = cv2.remap(gy, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            g = np.minimum(np.abs(sx * nx + sy * ny), cap) / cap
            out[s:s + 2048] = g @ model.wt
        return out


def _search(grads: _Gradients, model: _Model, c0: np.ndarray, th0: float, r_mm: float, th_range: float):
    """Coarse-to-fine pose search around (c0 detection px, th0). Returns (score, centre, theta)."""
    ppm = grads.ppm
    # thin shadow lines vanish under heavy blur, and then a neighbour's strong picture edges win: keep the
    # coarse search sharp and pay for it in poses instead
    step = 0.5 if r_mm <= 6 else 0.75
    sig = 0.5 if r_mm <= 6 else 1.0
    offs = np.arange(-r_mm, r_mm + 1e-9, step)
    ths = th0 + np.radians(np.arange(-th_range, th_range + 1e-9, 0.5))
    DX, DY, TH = np.meshgrid(offs, offs, ths, indexing="ij")
    C = c0 + np.stack([DX.ravel(), DY.ravel()], 1) * ppm
    sc = grads.score(model, C, TH.ravel(), sig)
    i = int(np.argmax(sc))
    best_c, best_t = C[i], float(TH.ravel()[i])
    dth = math.radians(0.25)
    step /= 2
    o = np.array([-1.0, 0.0, 1.0])
    for _ in range(200):
        sig = min(grads.levels, key=lambda s: abs(s - max(0.25, min(step, 2.0))))
        DX, DY, TH = np.meshgrid(o * step, o * step, o * dth, indexing="ij")
        C = best_c + np.stack([DX.ravel(), DY.ravel()], 1) * ppm
        T = best_t + TH.ravel()
        sc = grads.score(model, C, T, sig)
        i = int(np.argmax(sc))
        if sc[i] > sc[13] + 1e-9:  # a neighbour is strictly better: move there
            best_c, best_t = C[i], float(T[i])
            continue
        best_s = float(sc[13])  # the centre of the 3x3x3 neighbourhood is best: go finer
        if step <= 0.06:
            break
        step /= 2
        dth /= 2
    return best_s, best_c, best_t


# --------------------------------------------------------------------------- seeds


@dataclass
class _Seed:
    centre: np.ndarray  # detection px
    angle: float  # radians, of the min-area rectangle (mod 90 deg)
    size_mm: tuple[float, float]
    kind: str  # "photo" or "print"


def _stands_out(small: np.ndarray, white: np.ndarray) -> np.ndarray:
    """Everything clearly unlike the lid and the white frames on it."""
    d = np.linalg.norm(cv2.GaussianBlur(small[..., :3], (0, 0), 0.6) - white[:3], axis=2)
    return (d > 45).astype(np.uint8)


def _split_seeds(blob: np.ndarray, ppm_s: float, formats) -> list[_Seed]:
    """Prints with dark or coloured frames that lie so close together that they look like one shape."""
    h, w = blob.shape
    min_frame = min(f.frame_w * f.frame_h for f in formats) * ppm_s ** 2
    n, lab, st, _ = cv2.connectedComponentsWithStats(detect.fill_holes(blob), connectivity=4)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.3 * min_frame:
            continue
        for c in detect.classify_blob((lab == i).astype(np.uint8), 0, 0, ppm_s, formats, min_frame, [], (w, h)):
            e = c.quad[1] - c.quad[0]
            size = (float(np.linalg.norm(e)) / ppm_s, float(np.linalg.norm(c.quad[3] - c.quad[0])) / ppm_s)
            if match_frame(*size, formats)[1] < 0.06:
                out.append(_Seed(c.quad.mean(0), math.atan2(e[1], e[0]), size, "print"))
    return out


def unexplained(small: np.ndarray, ppm_s: float, factor: int, ppm: float, white: np.ndarray,
                fits: list[Fit]) -> bool:
    """Is there something about the size of a print on the glass that no fit covers?"""
    rest = detect.fill_holes(_stands_out(small, white))
    for fit in fits:
        cv2.fillConvexPoly(rest, np.round(detect.full_to_small(fit.frame_quad(ppm), factor)).astype(np.int32), 0)
    side = int(24 * ppm_s)  # narrower things, such as shadows and the edge of the lid, don't count
    return bool(cv2.erode(rest, np.ones((side, side), np.uint8), borderValue=0).any())


def _seeds(small: np.ndarray, lum: np.ndarray, ppm_s: float, white: np.ndarray, formats) -> list[_Seed]:
    raw = mask = _stands_out(small, white)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(1.2 * ppm_s) + 1,) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    min_img = min(f.image_w * f.image_h for f in formats) * ppm_s ** 2
    min_frame = min(f.frame_w * f.frame_h for f in formats) * ppm_s ** 2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.06 * min_img:
            continue
        cnt, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (cx, cy), (w, h), a = cv2.minAreaRect(max(cnt, key=cv2.contourArea))
        size = (w / ppm_s, h / ppm_s)
        if match_frame(*size, formats)[1] < 0.06:
            kind = "print"  # a dark or coloured frame: the whole print stands out from the lid
        elif match_image_area(*size, formats)[1] > 0.06 and st[i, cv2.CC_STAT_AREA] > 1.2 * min_frame and len(
                prints := _split_seeds(raw & (lab == i).astype(np.uint8), ppm_s, formats)) > 1:
            out.extend(prints)  # several of those, so close together that they look like one shape
            continue
        elif max(size) > 1.3 * max(max(f.image_w, f.image_h) for f in formats):
            continue  # not a picture (e.g. a dark object lying on the bed)
        elif min(size) < 8:
            continue  # a sliver (a dark edge strip of a pale picture) says little about where the print is
        else:
            kind = "photo"
        out.append(_Seed(np.array([cx, cy]), math.radians(a), size, kind))
    return out


def _print_seeds(lum: np.ndarray, ppm_s: float, lid: float, taken: np.ndarray, formats) -> list[_Seed]:
    """Print-coloured areas (darker than the lid) that no fit explains yet: e.g. a blank picture."""
    L = cv2.GaussianBlur(lum, (0, 0), 1.0 * ppm_s)
    mask = ((L < lid - 6) & (taken == 0)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(6 * ppm_s) + 1,) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    min_frame = min(f.frame_w * f.frame_h for f in formats) * ppm_s ** 2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.55 * min_frame:
            continue
        cnt, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (cx, cy), (w, h), a = cv2.minAreaRect(max(cnt, key=cv2.contourArea))
        out.append(_Seed(np.array([cx, cy]), math.radians(a), (w / ppm_s, h / ppm_s), "print"))
    return out


# --------------------------------------------------------------------------- full-res edge measurement


def _profiles(image, a, u, n, length, d0_mm, d1_mm, ppm, nseg, step_mm=0.02, line_mm=0.2, colour=False):
    """Brightness (or, with `colour`, RGB) profiles across a line (start a, unit direction u, unit normal n,
    all full-res px), in `nseg` segments along it: each the trimmed mean of the lines in that segment (writing
    and dust drop out). Returns (profiles nseg x M [x 3], ds mm, segment centres px, inside nseg x M)."""
    H, W = image.shape[:2]
    ds = np.arange(d0_mm, d1_mm + 1e-9, step_mm)
    seg_len = length / nseg
    m = max(5, int(seg_len / ppm / line_mm))
    ts = (np.arange(nseg)[:, None] + (np.arange(m)[None] + 0.5) / m) * seg_len  # nseg x m
    px = a[0] + ts[..., None] * u[0] + ds[None, None] * ppm * n[0]
    py = a[1] + ts[..., None] * u[1] + ds[None, None] * ppm * n[1]
    inside = ((px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)).all(axis=1)
    s = cv2.remap(image, px.reshape(nseg * m, -1).astype(np.float32), py.reshape(nseg * m, -1).astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if colour and s.ndim == 3:
        v = s[..., :3].astype(np.float32) * (1.0 / 257.0 if image.dtype == np.uint16 else 1.0)
        v = v.reshape(nseg, m, -1, 3)
    else:
        v = _lum(s).reshape(nseg, m, -1)
    srt = np.sort(v, axis=1)
    q = m // 4
    prof = srt[:, q:m - q].mean(axis=1)
    centres = a + ((np.arange(nseg) + 0.5) * seg_len)[:, None] * u
    return prof, ds, centres, inside


def _subpix_peak(g, k):
    if 0 < k < len(g) - 1:
        y0, y1, y2 = g[k - 1], g[k], g[k + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-9:
            return k + float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return float(k)


def _crossing(prof, j0, j1, level):
    """First fractional index in [j0, j1) where prof crosses `level`."""
    for j in range(max(0, j0), min(len(prof) - 1, j1)):
        a, b = prof[j] - level, prof[j + 1] - level
        if a == 0:
            return float(j)
        if a * b < 0:
            return j + a / (a - b)
    return None


def _noise(x):
    return 1.4826 * float(np.median(np.abs(np.diff(x)))) / math.sqrt(2) if len(x) > 3 else 0.0


def _frame_edge(prof, ds):
    """Frame edge in a profile running outward (ds increasing) from the frame to what lies beyond it.

    Beyond the edge there is a lit gap (a modest step up), the frame's shadow (a big step down), the
    neighbour's frame, or both. The frame's own brightness drifts gently over its last ~1.5 mm (the edge curls
    and catches the lamp), so: the innermost *sharp* step that is at least half as strong as the strongest
    one, located on the steepest point there."""
    dmm = ds[1] - ds[0]
    d1, d2 = max(1, int(round(0.04 / dmm))), int(round(0.25 / dmm))
    c = np.concatenate([[0.0], np.cumsum(prof, dtype=np.float64)])
    j = np.arange(d2, len(prof) - d2)
    step = np.abs((c[j + d2] - c[j + d1]) - (c[j - d1 + 1] - c[j - d2 + 1])) / (d2 - d1)
    if not len(step) or step.max() < 8:
        return None
    thr = max(8.0, 0.5 * float(step.max()))
    k = next(i for i in range(len(step)) if step[i] >= thr)
    while k + 1 < len(step) and step[k + 1] >= step[k]:
        k += 1  # climb to the local peak of the step
    i = int(j[k])
    sm = cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (0, 0), sigmaX=max(0.8, 0.02 / dmm)).ravel()
    g = np.abs(np.gradient(sm))
    lo, hi = max(1, i - d2), min(len(g) - 1, i + d2)
    # a shadow line is only ~0.15 mm wide, so the step above can't tell its two sides apart: the frame edge
    # is the innermost sharp rise or fall there, not the (often steeper) shadow -> lid one beyond it
    gw = g[lo:hi]
    peaks = [t for t in range(1, len(gw) - 1) if gw[t] >= gw[t - 1] and gw[t] >= gw[t + 1]
             and gw[t] >= 0.4 * gw.max()]
    kk = lo + (peaks[0] if peaks else int(np.argmax(gw)))
    # the scanner blurs the edge over a few px; mid-way would put half a shadow line (or lit gap) into the
    # FRAME crop, so take the last point that is still mostly frame: 20 % of the way to what lies beyond
    frame = float(np.median(prof[max(0, kk - int(0.5 / dmm)):max(1, kk - int(0.15 / dmm))]))
    far = prof[kk:min(len(prof), kk + int(0.15 / dmm))]
    falling = sm[min(len(sm) - 1, kk + 1)] < sm[max(0, kk - 1)]
    beyond = float(far.min() if falling else far.max()) if len(far) else frame
    x = _crossing(prof, kk - int(0.15 / dmm), kk + 1, frame + 0.2 * (beyond - frame))
    pos = x if x is not None else _subpix_peak(g, kk)
    return float(ds[0] + pos * dmm), float(step[k])


def _photo_edge(prof, ds):
    """Picture edge in an RGB profile (M x 3) running inward (ds increasing) from the border into the
    picture: the first clear colour jump against the border just behind it (the border's shading drifts
    slowly; the picture edge is sharp), located on the steepest point there. Colour, not brightness: a dark
    picture in a black frame differs mostly in hue."""
    dmm = ds[1] - ds[0]
    prof = prof.reshape(len(ds), -1)
    back0, back1 = int(round(0.6 / dmm)), int(round(0.15 / dmm))
    border = prof[ds < ds[0] + 2.0].mean(axis=1)
    T = max(10.0, 8 * _noise(border))
    run = max(2, int(round(0.04 / dmm)))
    sm = cv2.GaussianBlur(prof.T.astype(np.float32), (0, 0), sigmaX=max(0.8, 0.02 / dmm), sigmaY=0.01)
    g = np.linalg.norm(np.gradient(sm, axis=1), axis=0)
    for j in range(back0, len(prof) - run):
        ref = np.median(prof[j - back0:j - back1], axis=0)
        dev = np.linalg.norm(prof[j:j + run] - ref, axis=1)
        if (dev > T).all():
            lo, hi = max(1, j - int(round(0.1 / dmm))), min(len(g) - 1, j + int(round(0.3 / dmm)))
            k = lo + int(np.argmax(g[lo:hi]))
            jump = float(np.linalg.norm(prof[min(len(prof) - 1, j + run)] - ref))
            return float(ds[0] + _subpix_peak(g, k) * dmm), jump
    return None


@dataclass
class _Side:
    offset: float  # mm along the outward normal, relative to the model line
    angle: float  # radians, relative to the model line
    support: float  # fraction of segments on the line
    step: float  # median brightness step
    near_glass: bool


def _fit_side(pts_t, pts_d, tol=0.12):
    """Robust line d = a + b*t through (t, d) in mm. Returns (a, b, inlier mask) or None."""
    if len(pts_t) < 4:
        return None
    t, d = np.asarray(pts_t), np.asarray(pts_d)
    keep = np.abs(d - np.median(d)) < 0.6
    for _ in range(4):
        if keep.sum() < 4:
            return None
        b, a = np.polyfit(t[keep], d[keep], 1)
        r = np.abs(d - (a + b * t))
        new = r < max(tol, 2.5 * 1.4826 * float(np.median(r[keep])))
        if (new == keep).all():
            break
        keep = new
    if abs(b) > 0.03:  # > 1.7 deg off the model: not this edge
        return None
    return a, b, keep


def _measure_side(image, ppm, p0, p1, outward, inner_mm, outer_mm, edge_fn, nseg=10, inward=False,
                  colour=False):
    """Locate the edge across the model line p0->p1 (full-res px) in `nseg` segments and fit a line.
    Profiles run from inner_mm inside to outer_mm outside along `outward` (reversed when `inward`) and
    `edge_fn(prof, ds)` finds the edge in each."""
    L = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / L
    margin = 0.08 * L
    a = p0 + u * margin
    prof, ds, cen, inside = _profiles(image, a, u, outward, L - 2 * margin, -inner_mm, outer_mm, ppm, nseg,
                                      colour=colour)
    if inward:
        prof, ds, inside = prof[:, ::-1], -ds[::-1], inside[:, ::-1]
    T, D, steps = [], [], []
    near_glass = not inside.all()
    for i in range(nseg):
        if not inside[i].all():
            continue  # part of the profile is off the glass: the scanner's fall-off there fakes edges
        r = edge_fn(prof[i], ds)
        if r is None:
            continue
        d, st = r
        T.append(float((cen[i] - p0) @ u) / ppm)
        D.append(-d if inward else d)
        steps.append(st)
    fit = _fit_side(T, D)
    if fit is None:
        return None
    a_, b_, keep = fit
    if keep.sum() < max(4, 0.4 * nseg):
        return None
    mid = L / ppm / 2
    return _Side(a_ + b_ * mid, math.atan(b_), keep.sum() / nseg, float(np.median(np.array(steps)[keep])),
                 near_glass)


def _model_side(fit: Fit, ppm, w, h, cx, cy, side, theta_rel=0.0):
    """Endpoints (full-res px) and outward normal of side 0 top, 1 right, 2 bottom, 3 left of a canonical
    rectangle, for this fit's pose."""
    q = _rect(w, h, 0, 0)
    c, s = math.cos(theta_rel), math.sin(theta_rel)
    q = q @ np.array([[c, -s], [s, c]]).T + [cx, cy]
    a, b = fit.to_scan(q[side], ppm), fit.to_scan(q[(side + 1) % 4], ppm)
    u = (b - a) / np.linalg.norm(b - a)
    return a, b, np.array([u[1], -u[0]])


def _refine_frame(image, ppm, fit: Fit, reach_mm: float):
    f = fit.format
    fw, fh = fit.size_mm()
    sides = []
    for s in range(4):
        a, b, n = _model_side(fit, ppm, fw, fh, 0, 0, s)
        sides.append(_measure_side(image, ppm, a, b, n, reach_mm, reach_mm + 0.4, _frame_edge))
    ex, ey, dth, wts = 0.0, 0.0, [], []
    found_axes = 0
    size = {0: fh, 1: fw}
    nominal = {0: f.frame_h, 1: f.frame_w}
    span = size
    for axis, (lo, hi) in ((0, (0, 2)), (1, (3, 1))):  # axis 0: top/bottom -> y, axis 1: left/right -> x
        A, B = sides[lo], sides[hi]
        shift = None
        if A and B and abs(size[axis] + A.offset + B.offset - nominal[axis]) <= 0.5:
            shift = (B.offset - A.offset) / 2
            size[axis] += A.offset + B.offset
        else:
            # one side only, or two that disagree with the frame size: trust the clean side away from the
            # glass edge, then the one nearer to where the picture puts the frame
            cand = [(side.near_glass, abs(side.offset), sign * side.offset)
                    for side, sign in ((A, -1), (B, 1)) if side is not None]
            if cand:
                shift = min(cand)[2]
        if shift is not None:
            found_axes += 1
            if axis == 0:
                ey = shift
            else:
                ex = shift
    # a side tilted by +a towards its outward normal is the model turned by -a (same for all four sides)
    for s, side in enumerate(sides):
        if side is not None:
            L = span[0] if s in (1, 3) else span[1]
            dth.append(-side.angle)
            wts.append(side.support * L)
    if wts:
        fit.theta += float(np.average(dth, weights=wts))
    fit.centre = fit.to_scan(np.array([ex, ey]), ppm)
    fit.frame_size = (size[1], size[0])
    return sides, found_axes


def _refine_photo(image, ppm, fit: Fit):
    f = fit.format
    pcx, pcy, pw, ph = _photo_box(f)
    b = f.borders()
    border = [b["top"], b["right"], b["bottom"], b["left"]]
    sides = []
    for s in range(4):
        a, bb, n = _model_side(fit, ppm, pw, ph, pcx, pcy, s)
        # from the border inward into the picture
        outer = min(border[s] - 2.0, 3.0)  # clear of the frame edge's shading
        sides.append(_measure_side(image, ppm, a, bb, n, 3.0, outer, _photo_edge, nseg=8, inward=True,
                                    colour=True))
    # The picture is not always exactly square to the frame or to itself (corners off by up to ~0.5 deg), so
    # each edge keeps its own line; a missing one runs parallel to its opposite at the nominal size.
    lines = [(0.0, 0.0)] * 4
    flags = []
    for lo, hi in ((0, 2), (3, 1)):
        A, B = sides[lo], sides[hi]
        if A and B and abs(A.offset + B.offset) <= 1.2:
            lines[lo], lines[hi] = (A.offset, A.angle), (B.offset, B.angle)
        elif A or B:
            S, s_at = max(((s_, i) for s_, i in ((A, lo), (B, hi)) if s_), key=lambda x: x[0].step * x[0].support)
            lines[s_at] = (S.offset, S.angle)
            lines[hi if s_at == lo else lo] = (-S.offset, S.angle)
            if A and B:
                flags.append("photo_size_mismatch")
        else:
            flags.append("photo_fallback")
    fit.photo_lines = lines
    q = fit.photo_quad_mm(0.0)
    fit.photo_centre = q.mean(0)
    u = (q[1] - q[0]) + (q[2] - q[3])
    fit.photo_theta = math.atan2(u[1], u[0])
    fit.flags += [x for x in flags if x not in fit.flags]
    return sides


# --------------------------------------------------------------------------- driver


def _best_pose(grads, models, formats, c0_of, th0, r_of, th_range=2.0):
    """Best (score, format, centre, theta, orientation margin) over formats and the four ways a print can
    lie. c0_of(f, theta) gives the start centre (detection px), r_of(f) the search radius in mm (None: skip
    the format). The margin is how much better the best orientation scores than the best other one."""
    best, per_k = None, {}
    for f in formats:
        r = r_of(f)
        if r is None:
            continue
        for k in range(4):
            th = th0 + k * math.pi / 2
            sc, cc, tt = _search(grads, models[f.key], c0_of(f, th), th, r, th_range)
            per_k[(f.key, k)] = sc
            if best is None or sc > best[0]:
                best = (sc, f, cc, tt, k)
    if best is None:
        return None
    sc, f, cc, tt, k = best
    others = [v for (key, kk), v in per_k.items() if key == f.key and kk != k]
    return sc, f, cc, tt, sc - max(others, default=0.0)


def _finish(image, ppm, fit: Fit, refine_frame=True):
    """Full-res refinement, flags and confidence of a coarse fit."""
    H, W = image.shape[:2]
    fsides = [None] * 4
    axes = 2
    if refine_frame:
        for reach in (1.6, 0.8):
            fsides, axes = _refine_frame(image, ppm, fit, reach)
    psides = _refine_photo(image, ppm, fit)
    if fit.format.has_thick_bottom:
        # which border is the thick one decides the orientation; the coarse search can be unsure when the
        # picture barely differs from its frame (a dark picture in a black frame). Measure the picture the
        # other way round too and keep the reading whose edges are really there.
        alt = Fit(fit.format, fit.centre.copy(), fit.theta + math.pi, fit.photo_centre, 0.0, fit.score,
                  [f for f in fit.flags if f not in ("photo_fallback", "photo_size_mismatch")],
                  dict(fit.metrics), None, fit.frame_size)
        asides = _refine_photo(image, ppm, alt)

        def evidence(sides, f):
            bad = ("photo_fallback" in f) + ("photo_size_mismatch" in f)
            return (sum(s is not None for s in sides) - 2 * bad,
                    sum(s.step * s.support for s in sides if s is not None))

        e_this, e_alt = evidence(psides, fit.flags), evidence(asides, alt.flags)
        if e_alt > e_this:
            fit.__dict__.update(alt.__dict__)
            psides = asides
            fit.metrics["orient_flipped"] = True  # the picture decided the orientation, not the search
        if abs(e_alt[0] - e_this[0]) >= 1:  # the picture fits only one way round: no doubt left
            fit.metrics["orient_margin"] = max(fit.metrics.get("orient_margin", 0.0), 0.1)
    nf = sum(s is not None for s in fsides)
    support = float(np.mean([s.support if s else 0 for s in fsides]))
    fit.metrics.update({
        "coarse_score": round(fit.score, 3),
        "frame_sides_mm": [None if s is None else round(s.offset, 3) for s in fsides],
        "photo_sides_mm": [None if s is None else round(s.offset, 3) for s in psides],
        "frame_support": round(support, 3),
    })
    if refine_frame and axes < 2:
        fit.flags.append("frame_estimated")
    elif refine_frame and nf < 2:
        fit.flags.append("weak_edge")
    if fit.metrics.get("orient_margin", 1.0) < 0.03:
        fit.flags.append("orientation_ambiguous")

    def beyond(q):
        return max(0.0, float(max(-q[:, 0].min(), -q[:, 1].min(), q[:, 0].max() - (W - 1),
                                  q[:, 1].max() - (H - 1)))) / ppm

    fit.metrics["off_glass_mm"] = round(beyond(fit.frame_quad(ppm)), 2)
    if beyond(fit.photo_quad(ppm, 0.0)) > 0.2:
        fit.flags.append("partial")  # part of the picture itself wasn't scanned (missing frame is just filled)
    c_model = float(np.clip((fit.score - 0.5) / 0.4, 0, 1))
    c_frame = min(1.0, support / 0.6) if refine_frame else 0.8
    c_photo = sum(s is not None for s in psides) / 4
    c_orient = float(np.clip(fit.metrics.get("orient_margin", 1.0) / 0.1, 0, 1))
    fit.metrics["confidence"] = round(0.35 * c_model + 0.25 * c_frame + 0.25 * c_photo + 0.15 * c_orient, 3)
    return fit


def locate(image: np.ndarray, small: np.ndarray, factor: int, dpi: float, formats: list[Format],
           white: np.ndarray, lid: float) -> list[Fit]:
    """Fit every print on a white-lid scan. `small` is the box-downscaled (by `factor`) float image,
    `white` the frame/lid colour, `lid` the lid brightness."""
    ppm = dpi / 25.4
    ppm_s = ppm / factor
    lum = _lum(small)
    grads = _Gradients(lum, ppm_s)
    models = {f.key: _Model(f) for f in formats}
    seeds = _seeds(small, lum, ppm_s, white, formats)

    def to_small(p):
        return (p - (factor - 1) / 2.0) / factor

    def fit_seed(seed: _Seed) -> Fit | None:
        sw, sh = sorted(seed.size_mm)

        def dims(f):
            return sorted((f.image_w, f.image_h) if seed.kind == "photo" else (f.frame_w, f.frame_h))

        # a seed the size of a format's picture (or frame) is all of it: only that format, close by
        whole = [f.key for f in formats if max(abs(sw / dims(f)[0] - 1), abs(sh / dims(f)[1] - 1)) < 0.06]

        def r_of(f):
            mw, mh = dims(f)
            if whole:
                return 3.0 if f.key in whole else None
            if seed.kind != "photo" or sw > mw * 1.12 or sh > mh * 1.12:
                return None
            # part of a pale picture: the model must cover it, as far off-centre as it could sit
            return min(25.0, max(mw - sw, mh - sh, 0.0) / 2 + 3.0)

        def c0_of(f, th):
            if seed.kind != "photo":
                return seed.centre
            pcx, pcy, _, _ = _photo_box(f)  # the seed is the picture: put the frame centre where it belongs
            c, s_ = math.cos(th), math.sin(th)
            return seed.centre - np.array([pcx * c - pcy * s_, pcx * s_ + pcy * c]) * ppm_s

        r = _best_pose(grads, models, formats, c0_of, seed.angle, r_of)
        if r is None:
            return None
        sc, f, cc, tt, margin = r
        fit = Fit(f, cc * factor + (factor - 1) / 2.0, tt, np.array(_photo_box(f)[:2]), 0.0, sc)
        fit.metrics["orient_margin"] = round(margin, 3)
        return fit

    fits: list[Fit] = []

    def add(fit: Fit | None):
        if fit is None:
            return
        for i, o in enumerate(fits):
            if np.linalg.norm(o.centre - fit.centre) < 0.3 * min(fit.format.frame_w, fit.format.frame_h) * ppm:
                if fit.score > o.score:
                    fits[i] = fit
                return
        fits.append(fit)

    def explained(seed: _Seed) -> bool:
        p = seed.centre * factor + (factor - 1) / 2.0
        for o in fits:
            q = o.photo_quad(ppm, 0.0)
            if cv2.pointPolygonTest(q.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0:
                return True
        return False

    # biggest first: a whole picture fits fast, and the pieces of a pale one are then already explained
    for seed in sorted(seeds, key=lambda s: -s.size_mm[0] * s.size_mm[1]):
        if not explained(seed):
            add(fit_seed(seed))
    # prints no picture seed explained (a blank or very pale picture)
    taken = np.zeros(lum.shape, np.uint8)
    for fit in fits:
        q = to_small(fit.frame_quad(ppm))
        cv2.fillConvexPoly(taken, np.round(q).astype(np.int32), 1)
    taken = cv2.dilate(taken, np.ones((int(2 * ppm_s) + 1,) * 2, np.uint8))
    for seed in _print_seeds(lum, ppm_s, lid, taken, formats):
        fit = fit_seed(seed)
        if fit is not None and fit.score > 0.6:
            fit.flags.append("photo_seedless")
            add(fit)
    return [_finish(image, ppm, fit) for fit in fits]


def refit(image: np.ndarray, dpi: float, quad, formats: list[Format], snap: bool = True) -> Fit | None:
    """Fit the format model to a frame outline placed by hand (any corner order). With `snap` the pose is
    tuned to the real edges; without, the outline's centre and angle are kept and only the orientation
    (which border is the thick one) and the picture are found. None if no format has that size."""
    ppm = dpi / 25.4
    q = np.asarray(quad, np.float64)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    e1, e2 = q[1] - q[0], q[2] - q[1]
    w, h = np.linalg.norm(e1) / ppm, np.linalg.norm(e2) / ppm
    f0, err = match_frame(w, h, formats)
    if f0 is None or err > 0.15:
        return None
    th0 = math.atan2(e1[1], e1[0])
    # a local, ~200 dpi copy around the outline
    factor = max(1, int(round(ppm / (200 / 25.4))))
    m = int(15 * ppm)
    H, W = image.shape[:2]
    x0, y0 = max(0, int(q[:, 0].min()) - m), max(0, int(q[:, 1].min()) - m)
    x1, y1 = min(W, int(q[:, 0].max()) + m), min(H, int(q[:, 1].max()) + m)
    roi = image[y0:y1, x0:x1]
    hh, ww = roi.shape[:2]
    small = cv2.resize(roi[:hh // factor * factor, :ww // factor * factor], (ww // factor, hh // factor),
                       interpolation=cv2.INTER_AREA) if factor > 1 else roi
    grads = _Gradients(_lum(small), ppm / factor)
    models = {f.key: _Model(f) for f in formats}
    c_small = (c - [x0, y0] - (factor - 1) / 2.0) / factor
    sc, f, cc, tt, margin = _best_pose(grads, models, [f0], lambda f, th: c_small, th0,
                                       lambda f: 3.0 if snap else 0.0, 2.0 if snap else 0.0)
    if not snap:
        cc, tt = c_small, th0 + round((tt - th0) / (math.pi / 2)) * math.pi / 2
    fit = Fit(f, cc * factor + (factor - 1) / 2.0 + [x0, y0], tt, np.array(_photo_box(f)[:2]), 0.0, sc)
    fit.metrics["orient_margin"] = round(margin, 3)
    return _finish(image, ppm, fit, refine_frame=snap)


def warp_fixed(image: np.ndarray, quad: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Warp the oriented quad (TL, TR, BR, BL) to exactly `size`. Whatever lies past the edge of the scan is
    filled with the median colour of the crop's outer 3 % (frame colour) instead of smeared scanner edge."""
    from .crop import _dst
    w, h = size
    H, W = image.shape[:2]
    x0 = max(0, int(np.floor(quad[:, 0].min())) - 6)
    y0 = max(0, int(np.floor(quad[:, 1].min())) - 6)
    x1 = min(W, int(np.ceil(quad[:, 0].max())) + 7)
    y1 = min(H, int(np.ceil(quad[:, 1].max())) + 7)
    M = cv2.getPerspectiveTransform(np.float32(quad - [x0, y0]), _dst(w, h))
    out = cv2.warpPerspective(image[y0:y1, x0:x1], M, (w, h), flags=cv2.INTER_LANCZOS4,
                              borderMode=cv2.BORDER_REPLICATE)
    if quad[:, 0].min() >= 0 and quad[:, 1].min() >= 0 and quad[:, 0].max() <= W - 1 and quad[:, 1].max() <= H - 1:
        return out
    # which output pixels come from the scan (a few px inside its edge: the glass edge itself is dark)
    valid = np.zeros((y1 - y0, x1 - x0), np.uint8)
    e = 4
    valid[e if y0 == 0 else 0:(y1 - y0) - (e if y1 == H else 0), e if x0 == 0 else 0:(x1 - x0) - (e if x1 == W else 0)] = 1
    vm = cv2.warpPerspective(valid, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0).astype(bool)
    if not vm.all():
        b = max(2, int(0.03 * min(w, h)))
        band = np.zeros((h, w), bool)
        band[:b], band[-b:], band[:, :b], band[:, -b:] = True, True, True, True
        px = out[band & vm]
        if len(px):
            out[~vm] = np.median(px, axis=0).astype(out.dtype)
    return out
