"""Dust on the prints: sharp light specks and fibres are filled; soft picture highlights are left alone."""

import cv2
import numpy as np

from polascan import dust
from polascan.pipeline import Detection, remove_dust

PPM = 1200 / 25.4


def _picture(seed=0, size=900):
    """Soft, dark, grainy, like a night-time Polaroid."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.uniform(15, 70, (size, size, 3)).astype(np.float32), (0, 0), 25)
    base += rng.normal(0, 2.0, base.shape)
    return base


def _u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def test_specks_and_fibre_filled_highlights_kept():
    clean = _picture()
    img = clean.copy()
    specks = [(150, 200), (420, 610), (700, 300)]
    for x, y in specks:
        cv2.circle(img, (x, y), 3, (210, 210, 210), -1, cv2.LINE_AA)
    pts = np.array([[500, 150], [520, 170], [540, 165], [560, 190], [575, 230]], np.int32)
    cv2.polylines(img, [pts], False, (190, 190, 190), 3, cv2.LINE_AA)  # a fibre
    # a soft highlight in the picture (bokeh) and a bright lamp with a small sharp spark beside it
    soft = np.zeros(img.shape[:2], np.float32)
    cv2.circle(soft, (300, 650), 9, 1.0, -1)
    soft = cv2.GaussianBlur(soft, (0, 0), 6)
    img += 150 * soft[..., None] / soft.max()
    cv2.circle(img, (650, 700), 25, (250, 240, 200), -1, cv2.LINE_AA)
    cv2.circle(img, (690, 700), 2, (250, 240, 200), -1, cv2.LINE_AA)
    img = _u8(img)

    mask = dust.find(img, PPM)
    for x, y in specks:
        assert mask[y, x], (x, y)
    assert mask[170, 520] and mask[230, 575]  # along the fibre
    assert not mask[650, 300]  # bokeh
    assert not mask[690:710, 640:700].any()  # lamp and spark
    assert mask.mean() < 0.01

    filled = dust._fill(img, mask)
    for x, y in specks:
        err = np.abs(filled[y - 3:y + 4, x - 3:x + 4].astype(float) - clean[y - 3:y + 4, x - 3:x + 4]).mean()
        assert err < 6, err
    untouched = mask == 0
    assert np.array_equal(filled[untouched], img[untouched])


def test_detection_crops_filled_and_undoable():
    """The specks are found on the PHOTO crop and filled at the same places in the FRAME crop."""
    photo_clean = _picture(1, 600)
    photo = photo_clean.copy()
    cv2.circle(photo, (300, 300), 3, (220, 220, 220), -1, cv2.LINE_AA)
    photo = _u8(photo)
    frame = np.full((800, 700, 3), 235, np.uint8)
    frame[100:700, 50:650] = photo  # picture 50 px in from the left, 100 px down
    fq = np.array([[1000, 2000], [1700, 2000], [1700, 2800], [1000, 2800]], np.float64)
    pq = np.array([[1050, 2100], [1650, 2100], [1650, 2700], [1050, 2700]], np.float64)
    d = Detection(fq, pq, "polaroid600", 0.0, 1.0, frame_img=frame.copy(), photo_img=photo.copy())
    remove_dust(d, PPM)
    assert len(d.dust) == 1
    assert np.abs(d.photo_img[300, 300].astype(int) - photo_clean[300, 300]).max() < 12
    assert np.abs(d.frame_img[400, 350].astype(int) - photo_clean[300, 300]).max() < 12
    assert np.array_equal(dust.restore(d.photo_img, d.dust_undo["photo"]), photo)
    assert np.array_equal(dust.restore(d.frame_img, d.dust_undo["frame"]), frame)
    # the stored outlines rebuild the same fix (reprocess)
    again, _ = dust.apply(photo, pq, dust.from_json(dust.to_json(d.dust)))
    assert np.abs(again.astype(int) - d.photo_img).max() <= 2


def test_16_bit():
    img = _picture(2, 500)
    cv2.circle(img, (250, 250), 3, (215, 215, 215), -1, cv2.LINE_AA)
    img16 = (np.clip(img, 0, 255) * 257).astype(np.uint16)
    mask = dust.find(img16, PPM)
    assert mask[250, 250]
    filled = dust._fill(img16, mask)
    assert filled.dtype == np.uint16 and filled[250, 250].max() < 100 * 257
