"""White frames on the white lid (no black paper): the frame is found outward from the photo."""

import numpy as np
import pytest

from polascan import synth
from polascan.pipeline import Params, Pipeline
from polascan.scanner import demo

DPI = 300
PPM = DPI / 25.4


def _scan(sky=False):
    """Two Polaroid 600 / i-Type prints lying sideways, 1.5 mm apart, like a real white-lid scan: frame 237
    on a lid of 242, a thin shadow on the lamp side of every edge and a bright
    rim on the other, photos with a bright strip if `sky`."""
    rng = np.random.default_rng(3)
    h, w = int(150 * PPM), int(240 * PPM)
    # on some scanners the lid is only a few levels brighter than the frame, under paper texture, so colour alone
    # can't separate them
    img = np.full((h, w, 3), 242.0)
    truths = []
    for x0 in (10.0, 10.0 + 107 + 1.5):
        y0 = 20.0
        X0, Y0, X1, Y1 = (round(v * PPM) for v in (x0, y0, x0 + 107, y0 + 88))
        img[Y0:Y1, X0:X1] = 237.0
        img[Y1:Y1 + round(0.4 * PPM), X0:X1] = 120.0  # shadow under the bottom edge
        img[Y0:Y1, X1:X1 + round(0.4 * PPM)] = 140.0  # and beside the right edge
        img[Y0 - round(0.3 * PPM):Y0, X0:X1] = 253.0  # a bright rim on the far side of the others
        img[Y0:Y1, X0 - round(0.3 * PPM):X0] = 253.0
        # sideways: the thick (22 mm) border on the left, 6 mm on top of the picture -> right side
        # the picture is 77 mm across the frame and 79 mm along it (measured on real 600 film)
        px0, py0 = x0 + 22, y0 + (88 - 77) / 2
        PX0, PY0, PX1, PY1 = (round(v * PPM) for v in (px0, py0, px0 + 79, py0 + 77))
        photo = rng.uniform(30, 160, (PY1 - PY0, PX1 - PX0, 3))
        if sky:
            photo[:, -round(6 * PPM):] = 214.0  # a hazy sky along one edge, close to frame-white
        img[PY0:PY1, PX0:PX1] = photo
        truths.append((x0, y0))
    img += rng.normal(0, 2.0, img.shape[:2])[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), truths


def _check(res, truths):
    assert len(res.detections) == 2
    for d in res.detections:
        assert d.format_key == "polaroid600", d.flags
        assert "photo_fallback" not in d.flags
        q = d.frame_quad / PPM
        w = np.linalg.norm(q[1] - q[0])
        h = np.linalg.norm(q[3] - q[0])
        assert abs(w - 88) < 0.6 and abs(h - 107) < 0.6, (w, h)  # oriented: thick border at the bottom
        assert d.metrics.get("fitted")


def test_white_frames_on_white_lid():
    img, truths = _scan()
    res = Pipeline().run(img, DPI, Params(background="light"))
    _check(res, truths)
    for d in res.detections:
        assert not ({"partial", "frame_estimated"} & set(d.flags)), d.flags


def test_bright_sky_at_photo_edge():
    img, truths = _scan(sky=True)
    res = Pipeline().run(img, DPI, Params(background="light"))
    _check(res, truths)


@pytest.mark.parametrize("name, count", [("bed-001", 6), ("bed-010", 6), ("bed-026", 3)])
def test_real_polaroids(name, count):
    """Real scans, white frames on a white lid: some touching, some at odd angles."""
    res = Pipeline().run(demo.load_bed(demo.BEDS / f"{name}.webp"), demo.DPI, Params(background="light"))
    assert [d.format_key for d in res.detections] == ["polaroid600"] * count
    assert not res.needs_review(0.7), res.review_reasons(0.7)


@pytest.mark.parametrize("seed", [3, 10, 31])
def test_dark_prints_close_together(seed):
    """These lie so close that they look like one shape. They used to be dropped without a word."""
    scan = synth.random_scan(seed, dpi=300, background="light")
    res = Pipeline().run(scan.image, scan.dpi, Params(background="light"))
    assert len(res.detections) == len(scan.truths)


def test_something_unknown_on_the_glass_is_flagged():
    bed = demo.load_bed(demo.BEDS / "bed-026.webp")
    h, w = bed.shape[:2]
    bed[round(h * 0.88):, :round(w * 0.8)] = (60, 50, 45)  # too large and long to be any print
    res = Pipeline().run(bed, demo.DPI, Params(background="light"))
    assert "something_missed" in res.flags and res.needs_review(0.7)
