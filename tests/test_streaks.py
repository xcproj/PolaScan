"""Dust inside the scanner: a fixed haze line along the scan that lifts the shadows of every print under it."""

import json

import numpy as np

from polascan import streaks
from polascan.pipeline import Params, Pipeline

DPI = 300
PPM = DPI / 25.4


def _scan(seed=0):
    """A white lid with three rows of dark-ish pictures, like prints lying in two columns."""
    rng = np.random.default_rng(seed)
    h, w = int(250 * PPM), int(210 * PPM)
    img = np.full((h, w, 3), 245.0)
    for y0 in (8, 90, 172):
        for x0 in (15, 120):
            Y0, X0, Y1, X1 = (round(v * PPM) for v in (y0, x0, y0 + 70, x0 + 70))
            ramp = np.linspace(15, rng.uniform(40, 200), Y1 - Y0)[:, None, None]  # shadows into midtones
            img[Y0:Y1, X0:X1] = ramp + rng.normal(0, 3, (Y1 - Y0, X1 - X0, 3))
    img += rng.normal(0, 1.5, img.shape)
    return img


def _add_streak(img, x_mm=150.0, width_mm=0.85, lift=13.0):
    """The measured profile: a soft-edged band, full lift in the shadows, none at white."""
    x = np.arange(img.shape[1]) / PPM
    profile = np.clip(1 - np.abs(x - x_mm) / (width_mm / 2), 0, 1) ** 0.5
    s = np.interp(img / 255, streaks.SHAPE_V, streaks.SHAPE)
    return img + lift * profile[None, :, None] * s


def _u8(img):
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def test_streak_found_and_removed():
    clean = _scan()
    img = _u8(_add_streak(clean))
    found = streaks.find(img, DPI)
    assert len(found) == 1
    st = found[0]
    assert st.x0 <= round(150 * PPM) < st.x1
    assert (st.x1 - st.x0) / PPM < 2.5
    fixed = streaks.remove(img, found)
    band = slice(st.x0, st.x1)
    dark = clean[:, band].mean(2) < 60
    err_before = np.abs(img[:, band].astype(float) - clean[:, band])[dark].mean()
    err_after = np.abs(fixed[:, band].astype(float) - clean[:, band])[dark].mean()
    assert err_before > 4 and err_after < 0.25 * err_before, (err_before, err_after)
    assert np.array_equal(fixed[:, : st.x0], img[:, : st.x0])  # nothing else touched
    assert streaks.find(fixed, DPI) == []
    json.dumps(st.to_json())  # saved with the geometry


def test_clean_scan_and_picture_lines_left_alone():
    img = _scan(1)
    # a lamp post in one picture: a bright vertical line, but only across one print
    X = round(40 * PPM)
    img[round(90 * PPM):round(160 * PPM), X:X + 4] += 30
    img = _u8(img)
    assert streaks.find(img, DPI) == []
    assert streaks.remove(img, []) is img


def test_pipeline_keeps_raw_and_records_streak():
    img = _u8(_add_streak(_scan(2)))
    before = img.copy()
    res = Pipeline().run(img, DPI, Params(background="light"), keep_images=False)
    assert np.array_equal(img, before)  # the raw scan is never changed
    assert len(res.streaks) == 1
    assert streaks.Streak.from_json(res.streaks[0].to_json()).x0 == res.streaks[0].x0
    res = Pipeline().run(img, DPI, Params(background="light", remove_streaks=False), keep_images=False)
    assert res.streaks == []
