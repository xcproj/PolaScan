"""Scanner streaks: dust inside a flatbed's optics adds a fixed haze to a few sensor columns.

Every row of a scan is read by the same sensor pixels, so a speck on the lens or mirror shows up as a
faint straight line along the whole length of the scan (along the image columns). It lifts shadows by
up to ~15 levels and fades out towards white, so on a print it looks like a crease across the dark parts
of the picture only.

The haze stays at the same columns while the image under it changes from row to row, so it can be
measured from the scan itself: compare each column with its neighbours over thousands of dark, smooth
rows. A found streak is modelled per column and channel as  observed = true + a[x] * s(true)  with
the scanner's fall-off s (1 in the shadows, 0 at white) and inverted exactly. The raw scan is never changed;
the pipeline works on a corrected copy and the model is stored with the geometry.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

ROW_DPI = 300  # rows are sampled at this resolution for measuring (a streak runs the whole scan)
DARK = 0.20  # "shadow" = neighbours below this fraction of full scale
FLAT = 0.015  # left/right neighbours this close -> the pixel is on smooth content
MIN_HIT = 0.008  # column lifted by >= ~2 levels (8 bit) counts as part of a streak
MIN_PEAK = 0.016  # a streak must lift shadows by >= ~4 levels somewhere
MAX_WIDTH_MM = 5.0
N_BINS = 20
# Fall-off of the lift with brightness (1 = full lift in the shadows, 0 = none at white), measured on
# a flatbed over ~70k smooth pixels from 6 scans. It is a property of the scanner's optics, not of the
# picture, so only the strength per column is measured on each scan.
SHAPE_V = np.linspace(0, 1, N_BINS + 1)
SHAPE = np.array([1.0, 1.0, 0.99, 0.94, 0.86, 0.78, 0.72, 0.62, 0.46, 0.28, 0.18,
                  0.14, 0.12, 0.11, 0.10, 0.08, 0.06, 0.04, 0.03, 0.015, 0.0])


@dataclass
class Streak:
    x0: int  # first corrected column
    x1: int  # one past the last
    amp: np.ndarray  # (x1-x0, C) shadow lift per column/channel, fraction of full scale
    shape: np.ndarray  # (C, N_BINS + 1) fall-off s(v) at v = 0, 1/N_BINS, ... 1

    def to_json(self) -> dict:
        return {"x0": self.x0, "x1": self.x1, "amp": np.round(self.amp, 5).tolist(),
                "shape": np.round(self.shape, 4).tolist()}

    @classmethod
    def from_json(cls, d: dict) -> "Streak":
        return cls(int(d["x0"]), int(d["x1"]), np.asarray(d["amp"], np.float64),
                   np.asarray(d["shape"], np.float64))


def _full_scale(image: np.ndarray) -> float:
    return 65535.0 if image.dtype == np.uint16 else 255.0


def _channels(image: np.ndarray, rows: slice, cols: slice) -> np.ndarray:
    """(rows, cols, C) float32 in 0..1."""
    a = image[rows, cols]
    if a.ndim == 2:
        a = a[:, :, None]
    return a.astype(np.float32) / _full_scale(image)


def _rows(H: int, dpi: float) -> slice:
    return slice(0, H, max(1, int(round(dpi / ROW_DPI))))


def _column_lift(g: np.ndarray, d: int, min_count: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """Median lift of every column over the mean of the columns d to either side, on dark smooth rows."""
    H, W = g.shape
    lift = np.zeros(W, np.float32)
    count = np.zeros(W, np.int64)
    L, C, R = g[:, : W - 2 * d], g[:, d: W - d], g[:, 2 * d:]
    ref = (L + R) / 2
    ok = (ref < DARK) & (np.abs(L - R) < FLAT)
    diff = np.where(ok, C - ref, np.nan)
    count[d: W - d] = ok.sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (no dark rows) -> 0 below
        med = np.nanmedian(diff, axis=0)
    lift[d: W - d] = np.nan_to_num(med)
    lift[count < min_count] = 0
    return lift, count


def find(image: np.ndarray, dpi: float) -> list[Streak]:
    """Streaks along the columns of a full-res scan (empty list if it is clean)."""
    ppm = dpi / 25.4
    H, W = image.shape[:2]
    if H < 400 or W < 100:
        return []
    rows = _rows(H, dpi)
    g = _channels(image, rows, slice(None)).mean(2)
    d = max(3, int(round(2.5 * ppm)))
    lift, _ = _column_lift(g, d)

    hit = lift > MIN_HIT
    groups, start = [], None
    gap = max(2, int(round(0.05 * ppm)))
    last = -10 ** 9
    for x in np.flatnonzero(hit):
        if start is None or x - last > gap:
            if start is not None:
                groups.append((start, last + 1))
            start = x
        last = x
    if start is not None:
        groups.append((start, last + 1))

    out = []
    for a, b in groups:
        if b - a > MAX_WIDTH_MM * ppm or lift[a:b].max() < MIN_PEAK or b - a < 2:
            continue
        if not _runs_full_length(g, a, b, d, float(lift[a:b].max())):
            continue
        s = _model(image, a, b, ppm)
        if s is not None:
            out.append(s)
    return out


def _runs_full_length(g: np.ndarray, a: int, b: int, d: int, peak: float) -> bool:
    """A scanner streak lifts the same columns everywhere; picture content doesn't line up like that."""
    H = g.shape[0]
    xs = slice(max(0, a - d), min(g.shape[1], b + d))
    seen = []
    for k in range(4):
        part = g[k * H // 4:(k + 1) * H // 4, xs]
        lift, count = _column_lift(part, d, 40)
        core = slice(a - xs.start, b - xs.start)
        if count[core].max(initial=0) >= 40:
            seen.append(float(lift[core].max(initial=0)))
    return sum(v >= 0.5 * peak for v in seen) >= 2  # (a quarter with few dark pixels can read high)


def _model(image: np.ndarray, a: int, b: int, ppm: float) -> Streak | None:
    H, W = image.shape[:2]
    m = max(2, int(round(0.3 * ppm)))  # clear of the streak's soft edge
    k = max(2, int(round(0.3 * ppm)))  # reference width
    x0, x1 = max(0, a - m // 2), min(W, b + m // 2)
    if x0 - m - k < 0 or x1 + m + k > W:
        return None
    rows = _rows(H, ppm * 25.4)
    L = _channels(image, rows, slice(x0 - m - k, x0 - m)).mean(1)  # (h, C)
    R = _channels(image, rows, slice(x1 + m, x1 + m + k)).mean(1)
    band = _channels(image, rows, slice(x0, x1))  # (h, n, C)
    n = x1 - x0
    t = (np.arange(n) + m + (k - 1) / 2 + 0.5) / (n + 2 * m + k)  # position between the two references
    ref = L[:, None, :] + (R - L)[:, None, :] * t[None, :, None]
    C = band.shape[2]
    amp = np.zeros((n, C))
    for c in range(C):
        use = (np.abs(L[:, c] - R[:, c]) < FLAT) & ((L[:, c] + R[:, c]) / 2 < 0.25)
        if use.sum() < 150:
            return None
        r = ref[use, :, c]
        amp[:, c] = np.median((band[use, :, c] - r) / np.interp(r, SHAPE_V, SHAPE), axis=0)
    amp = np.clip(amp, 0, None)
    if amp.max(0).mean() < MIN_PEAK:  # measured against the far references too
        return None
    return Streak(int(x0), int(x1), amp, np.tile(SHAPE, (C, 1)))


def remove(image: np.ndarray, streaks: list[Streak]) -> np.ndarray:
    """Corrected copy of the scan (the input itself if there is nothing to remove)."""
    if not streaks:
        return image
    out = image.copy()
    fs = _full_scale(image)
    v = np.linspace(0, 1, 1025)
    centres = np.linspace(0, 1, N_BINS + 1)
    for st in streaks:
        C = st.shape.shape[0]
        for i, x in enumerate(range(st.x0, st.x1)):
            for c in range(C):
                a = st.amp[i, c]
                if a <= 0:
                    continue
                f = np.maximum.accumulate(v + a * np.interp(v, centres, st.shape[c]))  # true -> observed
                col = out[:, x, c] if out.ndim == 3 else out[:, x]
                true = np.interp(col.astype(np.float32) / fs, f, v)
                col[:] = np.clip(np.rint(true * fs), 0, fs).astype(out.dtype)
    return out
