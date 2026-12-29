"""Detection / cropping accuracy on synthetic scans with known ground truth."""

import numpy as np
import pytest

from helpers import evaluate, summarize
from polascan import synth
from polascan.formats import DEFAULT_FORMATS

F = {f.key: f for f in DEFAULT_FORMATS}
SMALL = [F["polaroidgo"], F["instaxmini"], F["instaxsquare"]]
ALL = DEFAULT_FORMATS

FRAME_TOL_MM = 0.3
PHOTO_TOL_MM = 0.5
ANGLE_TOL = 1.0


def styled(pls, rng, colours=("white",), styles=("busy", "plain", "dark", "bright"), writing=0.3):
    for p in pls:
        p["colour"] = colours[rng.integers(len(colours))]
        p["style"] = styles[rng.integers(len(styles))]
        p["writing"] = bool(rng.random() < writing)
    return pls


def check(scan, expect_clean=True, frame_tol=FRAME_TOL_MM, photo_tol=PHOTO_TOL_MM, **kw):
    res, matches = evaluate(scan, **kw)
    info = summarize(res, matches)
    assert len(res.detections) == len(scan.truths), info
    for m in matches:
        assert m is not None, info
        assert m["format_ok"], info
        assert m["frame_err_mm"] < frame_tol, info
        assert m["angle_err"] < ANGLE_TOL, info
        assert m["photo_err_mm"] < photo_tol, info
    if expect_clean:
        assert not res.needs_review(0.7), info
    return res, matches


# ---------------------------------------------------------------- layouts

@pytest.mark.parametrize("seed", range(3))
def test_single_random_rotation(seed):
    rng = np.random.default_rng(seed)
    pls = styled(synth.random_layout(rng, [F["polaroid600"]], 1), rng)
    check(synth.compose(pls, dpi=300, seed=seed))


@pytest.mark.parametrize("seed", range(3))
def test_grid_2x2_polaroid600(seed):
    rng = np.random.default_rng(10 + seed)
    pls = styled(synth.grid_layout(F["polaroid600"], 2, 2, gap_mm=3, jitter_deg=4, rng=rng), rng)
    check(synth.compose(pls, dpi=300, seed=seed))


@pytest.mark.parametrize("key", ["polaroidgo", "instaxmini"])
def test_grid_2x3_small_formats(key):
    rng = np.random.default_rng(20)
    pls = styled(synth.grid_layout(F[key], 2, 3, gap_mm=2, jitter_deg=3, rng=rng), rng)
    check(synth.compose(pls, dpi=300, seed=20))


def test_grid_rotated_90():
    rng = np.random.default_rng(21)
    pls = styled(synth.grid_layout(F["polaroidgo"], 3, 3, gap_mm=2, jitter_deg=3, rng=rng, rotate90=True), rng)
    check(synth.compose(pls, dpi=300, seed=21))


@pytest.mark.parametrize("seed", range(6))
def test_random_mixed_formats_any_rotation(seed):
    rng = np.random.default_rng(100 + seed)
    n = 1 + seed  # 1..6 per scan
    pls = styled(synth.random_layout(rng, SMALL if n > 3 else ALL, n, min_gap_mm=1.0), rng)
    assert len(pls) == n
    check(synth.compose(pls, dpi=300, seed=seed, specks=10))


@pytest.mark.parametrize("seed", range(4))
def test_close_spacing(seed):
    rng = np.random.default_rng(200 + seed)
    pls = styled(synth.random_layout(rng, SMALL, 4, min_gap_mm=0.4, max_gap_mm=1.0), rng)
    check(synth.compose(pls, dpi=300, seed=seed))


@pytest.mark.parametrize("n", [3, 5])
def test_odd_counts(n):
    rng = np.random.default_rng(300 + n)
    pls = styled(synth.random_layout(rng, SMALL, n, min_gap_mm=2), rng)
    check(synth.compose(pls, dpi=300, seed=n))


# ---------------------------------------------------------------- frames / backgrounds

@pytest.mark.parametrize("seed", range(3))
def test_black_frames_light_background(seed):
    rng = np.random.default_rng(400 + seed)
    pls = styled(synth.random_layout(rng, ALL, 3, min_gap_mm=1.5), rng, colours=("black",))
    check(synth.compose(pls, dpi=300, background="light", seed=seed))


@pytest.mark.parametrize("seed", range(3))
def test_coloured_frames_dark_background(seed):
    rng = np.random.default_rng(500 + seed)
    pls = styled(synth.random_layout(rng, ALL, 3, min_gap_mm=1.5), rng,
                 colours=("blue", "pink", "yellow", "green", "white"))
    check(synth.compose(pls, dpi=300, seed=seed))


def test_coloured_frames_light_background():
    rng = np.random.default_rng(510)
    pls = styled(synth.random_layout(rng, ALL, 3, min_gap_mm=1.5), rng, colours=("blue", "green", "black"))
    check(synth.compose(pls, dpi=300, background="light", seed=510))


def test_black_frame_on_dark_background_is_flagged():
    """Wrong background setting: frame is invisible -> must not be saved silently."""
    rng = np.random.default_rng(520)
    pls = styled(synth.random_layout(rng, [F["polaroid600"]], 1), rng, colours=("paperblack",), styles=("busy",))
    scan = synth.compose(pls, dpi=300, background="dark", seed=520)
    res, _ = evaluate(scan)
    assert res.needs_review(0.7)


# ---------------------------------------------------------------- touching

@pytest.mark.parametrize("angle", [0.0, 180.0])
def test_touching_aligned_pair(angle):
    go = F["polaroidgo"]
    pls = [{"fmt": go, "cx_mm": 60, "cy_mm": 100, "angle": angle},
           {"fmt": go, "cx_mm": 60 + go.frame_w, "cy_mm": 100, "angle": angle}]
    rng = np.random.default_rng(600)
    styled(pls, rng, styles=("busy",), writing=0)
    res, matches = check(synth.compose(pls, dpi=300, seed=600), expect_clean=False,
                         frame_tol=0.8, photo_tol=1.0)
    assert res.needs_review(0.7)  # touching -> user confirms


def test_touching_rotated_pair():
    rng = np.random.default_rng(601)
    pls = synth.random_layout(rng, [F["instaxmini"]], 2, min_gap_mm=0.0, max_gap_mm=0.15)
    assert len(pls) == 2
    styled(pls, rng, styles=("busy",), writing=0)
    scan = synth.compose(pls, dpi=300, seed=601)
    res, matches = evaluate(scan)
    assert len(res.detections) == 2, summarize(res, matches)
    assert all(m is not None and m["frame_err_mm"] < 1.0 and m["angle_err"] < 1.0 for m in matches), \
        summarize(res, matches)


# ---------------------------------------------------------------- input variants

def test_16bit_matches_8bit():
    rng = np.random.default_rng(700)
    pls = styled(synth.random_layout(rng, SMALL, 3, min_gap_mm=2), rng)
    scan = synth.compose(pls, dpi=300, seed=700)
    r8, m8 = evaluate(scan)
    scan.image = scan.image.astype(np.uint16) * 257
    r16, m16 = evaluate(scan)
    assert len(r8.detections) == len(r16.detections) == 3
    for a, b in zip(m8, m16):
        assert abs(a["frame_err_mm"] - b["frame_err_mm"]) < 0.02
        assert b["det"].format_key == a["det"].format_key


def test_partial_at_scan_edge_is_flagged():
    go = F["polaroidgo"]
    pls = [{"fmt": go, "cx_mm": 15, "cy_mm": 100, "angle": 10.0},  # hangs off the left edge
           {"fmt": go, "cx_mm": 120, "cy_mm": 100, "angle": 5.0}]
    styled(pls, np.random.default_rng(800))
    scan = synth.compose(pls, dpi=300, seed=800)
    res, _ = evaluate(scan)
    assert any("partial" in d.flags for d in res.detections)
    assert res.needs_review(0.7)


def test_expected_count_mismatch_triggers_review():
    rng = np.random.default_rng(900)
    pls = styled(synth.random_layout(rng, SMALL, 3, min_gap_mm=2), rng)
    scan = synth.compose(pls, dpi=300, seed=900)
    res, _ = evaluate(scan, expected_count=4)
    assert any(f.startswith("expected 4 Polaroids") for f in res.flags)
    assert res.needs_review(0.7)


@pytest.mark.slow
def test_600dpi():
    rng = np.random.default_rng(1000)
    pls = styled(synth.random_layout(rng, ALL, 3, min_gap_mm=1), rng)
    check(synth.compose(pls, dpi=600, seed=1000))
