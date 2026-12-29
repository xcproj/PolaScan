"""Arrange: order persistence, seeding from an earlier order.csv, export dates, and the window."""

import csv
import datetime as dt
import os
import time

import numpy as np
import pytest
from PIL import Image

from polascan import arrange, imageio


def make_session(root, nums, bits=8):
    for kind, shape in (("frames", (60, 50, 3)), ("photos", (40, 40, 3))):
        (root / kind).mkdir(parents=True, exist_ok=True)
        for n in nums:
            dtype = np.uint16 if bits == 16 else np.uint8
            arr = np.full(shape, n * (257 if bits == 16 else 1), dtype)
            imageio.save_tiff(root / kind / f"polaroid_{n:04d}_{kind[:-1]}.tif", arr, 1200)
    return root


def test_load_defaults_to_number_order(tmp_path):
    make_session(tmp_path, [3, 1, 2])
    assert [i.polaroid for i in arrange.load(tmp_path)] == [1, 2, 3]


def test_save_load_roundtrip_adds_new_and_drops_deleted(tmp_path):
    make_session(tmp_path, [1, 2, 3])
    arrange.save(tmp_path, [arrange.Item(3, "2026-10-12", "first look"), arrange.Item(9), arrange.Item(1)])
    items = arrange.load(tmp_path)
    assert [i.polaroid for i in items] == [3, 1, 2]  # 9 is gone, 2 is new and goes last
    assert items[0].day == "2026-10-12" and items[0].note == "first look"


def test_seed_from_earlier_order_csv(tmp_path):
    make_session(tmp_path, [1, 2])
    (tmp_path / "ordered").mkdir()
    with open(tmp_path / "ordered" / "order.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "polaroid", "estimated_moment", "event", "placed_by", "upload_date"])
        w.writerow([1, "0002", "Oct 12 16:43", "First look", "x", ""])
        w.writerow([2, "0001", "Oct 10 18:05", "Pizza", "x", ""])
    items = arrange.load(tmp_path)
    year = dt.date.today().year
    assert [(i.polaroid, i.day, i.note) for i in items] == [(2, f"{year}-10-12", "First look"),
                                                            (1, f"{year}-10-10", "Pizza")]


@pytest.mark.parametrize("bits", [8, 16])
def test_export_dates_in_sequence(tmp_path, bits):
    make_session(tmp_path, [1, 2, 3], bits)
    (tmp_path / "ordered" / "frames").mkdir(parents=True)
    stale = tmp_path / "ordered" / "frames" / "001_polaroid_0009.jpg"
    stale.write_bytes(b"old")
    keep = tmp_path / "ordered" / "frames" / "mine.txt"
    keep.write_text("not ours")
    items = [arrange.Item(2, "2026-10-12", "Wedding"), arrange.Item(3), arrange.Item(1)]
    start = dt.datetime(2026, 10, 20, 9, 0)
    out = arrange.export(tmp_path, items, ("frames", "photos"), "Meetup 26", start=start)
    files = sorted(p.name for p in (out / "frames").glob("*.jpg"))
    assert files == ["001_polaroid_0002.jpg", "002_polaroid_0003.jpg", "003_polaroid_0001.jpg"]
    assert not stale.exists() and keep.exists()
    stamps = []
    for name in files:
        with Image.open(out / "frames" / name) as im:
            ex = im.getexif()
            stamps.append(ex.get_ifd(0x8769)[0x9003])
            if name.startswith("001"):
                assert ex[0x010E] == "Meetup 26 - Mon Oct 12 - Wedding"
                assert im.getpixel((5, 5))[0] == 2
    assert stamps == ["2026:10:20 09:01:00", "2026:10:20 09:02:00", "2026:10:20 09:03:00"]
    assert len(list((out / "photos").glob("*.jpg"))) == 3
    assert (out / "order.csv").exists()


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_window_reorders_and_saves(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from polascan.gui import theme
    from polascan.gui.arrange import ROLE, ArrangeWindow

    app = QApplication.instance() or QApplication([])
    theme.load_fonts()
    make_session(tmp_path, [1, 2, 3, 4])
    w = ArrangeWindow(tmp_path)
    t_end = time.monotonic() + 20
    while len(w.pixmaps) < 4 and time.monotonic() < t_end:
        app.processEvents()
        time.sleep(0.02)
    assert len(w.pixmaps) == 4
    w.grid.setCurrentRow(2)  # #3
    w.nudge(-1)
    w.nudge(-1)
    assert [i.polaroid for i in arrange.load(tmp_path)] == [3, 1, 2, 4]
    w.grid.clearSelection()
    w.grid.item(3).setSelected(True)  # #4
    w.day.picked.emit("1987-07-04")
    assert w.grid.item(3).data(ROLE).day == "1987-07-04"
    w.sort_by_day()
    assert [i.polaroid for i in arrange.load(tmp_path)] == [4, 3, 1, 2]
    w.close()


def test_drop_moves_selection_before_or_after_target(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QApplication
    from polascan.gui.arrange import ROLE, ArrangeWindow

    app = QApplication.instance() or QApplication([])
    make_session(tmp_path, list(range(1, 11)))
    w = ArrangeWindow(tmp_path)
    w.resize(900, 600)
    w.show()
    app.processEvents()
    g = w.grid

    def drop(rows, onto, right):
        g.clearSelection()
        for r in rows:
            g.item(r).setSelected(True)
        rect = g.visualItemRect(g.item(onto))
        pos = QPointF(rect.right() - 4 if right else rect.left() + 4, rect.center().y())
        mime = g.model().mimeData([g.indexFromItem(g.item(r)) for r in rows])
        g.dropEvent(QDropEvent(pos, Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier))
        return [g.item(i).data(ROLE).polaroid for i in range(g.count())]

    assert drop([0], 4, False) == [2, 3, 4, 1, 5, 6, 7, 8, 9, 10]
    assert drop([9], 0, False) == [10, 2, 3, 4, 1, 5, 6, 7, 8, 9]
    assert drop([1, 2], 9, True) == [10, 4, 1, 5, 6, 7, 8, 9, 2, 3]
    assert [i.polaroid for i in arrange.load(tmp_path)] == [10, 4, 1, 5, 6, 7, 8, 9, 2, 3]
    w.close()


def test_note_survives_a_thumbnail_arriving(tmp_path):
    """Thumbnails load in the background; one turning up must not wipe a note that's being typed."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from polascan.gui.arrange import ArrangeWindow

    app = QApplication.instance() or QApplication([])
    make_session(tmp_path, [1, 2])
    w = ArrangeWindow(tmp_path)
    assert w.note.placeholderText() == "What was going on?"  # one selected, so not "Several notes"
    w.note.setText("half a no")
    w._thumb_ready(1, blank_image(10))
    assert w.note.text() == "half a no"
    w.close()  # finishes the note
    app.processEvents()
    assert arrange.load(tmp_path)[0].note == "half a no"


def blank_image(size):
    from PySide6.QtGui import QImage
    img = QImage(size, size, QImage.Format_RGB888)
    img.fill(0)
    return img


def test_damaged_order_is_set_aside(tmp_path):
    make_session(tmp_path, [1, 2])
    (tmp_path / "order.json").write_text("{not json", encoding="utf-8")
    assert [i.polaroid for i in arrange.load(tmp_path)] == [1, 2]
    assert len(list(tmp_path.glob("order.json.*.damaged"))) == 1
