"""The whole flow through the window, headless, with the demo scanner."""

import errno
import json
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402

from polascan import imageio  # noqa: E402
from polascan.gui import app as gui_app  # noqa: E402
from polascan.gui import theme  # noqa: E402
from polascan.gui.settings import DEMO, FOLDER, ScanSettings, Settings  # noqa: E402
from polascan.gui.settings_window import SettingsWindow  # noqa: E402
from polascan.gui.window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return gui_app.create_app()


@pytest.fixture
def settings(tmp_path):
    """Settings in a file of their own. Never use Settings() in a test: that's the real ones."""
    s = Settings(QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    s.sounds = False
    s.update(mode=DEMO)
    return s


@pytest.fixture
def window(qapp, settings, tmp_path):
    w = MainWindow(settings)
    w.reviews = []
    w.open_session(tmp_path / "out")
    yield w
    w._pending = None
    w._raw_failures.clear()
    w.close()


def answer_reviews(w, action="accept", first=lambda w: None):
    """Answer every review with `action`, after running `first` on the first one."""
    def auto(win):
        w.reviews.append(win.overlay)
        if len(w.reviews) == 1:
            first(win)
        win.finish_review(action)
    w.auto_review = auto


def wait_for(qapp, cond, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def scan(qapp, w, until="waitswap"):
    w.start_scan()
    assert wait_for(qapp, lambda: w.state == until), f"{w.state}: {w.slab.title.text()} {w.error_details}"


def test_scan_save_swap_cycle(qapp, window, tmp_path):
    w = window
    answer_reviews(w)
    w.show()
    scan(qapp, w)
    assert "Swap the photos" in w.slab.title.text()
    assert w.slab["swapped"].isVisible() and not w.slab["scan"].isVisible()
    first = w.session.stats.saved
    assert len(w.results.tiles) == first >= 1 and w.slab.figure.text() == str(first)
    w._space()  # Space = Swapped
    assert wait_for(qapp, lambda: w.state == "waitswap" and w.session.stats.saved > first)
    assert wait_for(qapp, lambda: not w._raw_jobs)
    out, saved = tmp_path / "out", w.session.stats.saved
    assert len(list((out / "frames").glob("*.tif"))) == len(list((out / "photos").glob("*.tif"))) == saved
    assert len(list((out / "raw_scans").glob("scan_*.tif"))) == 2
    assert (out / "log.csv").read_text().count("\n") == saved + 1
    assert len(w.history) == 2
    w.show_history_entry(w.history[1])  # click back to the first scan
    assert w.work_title.text() == "Scan 001"
    w.finish_session()
    assert w.state == "nosession" and w.slab.title.text() == "All done."
    assert w.slab.figure.text() == str(saved)


def test_review_edit(qapp, window, tmp_path):
    def nudge(w):
        h = w.overlay._graphics[0].frame.handles[0]
        h.setPos(h.pos().x() + 1, h.pos().y() + 1)

    answer_reviews(window, first=nudge)
    window.settings.update(expected=17)  # an impossible count, so there is always a review
    scan(qapp, window)
    assert len(window.reviews) == 2  # the review, then a look at the edited crops
    assert window.session.stats.saved >= 1
    rows = (tmp_path / "out" / "log.csv").read_text().splitlines()
    assert "manual" in rows[1] and rows[1].count(",yes,") == 1
    assert wait_for(qapp, lambda: not window._raw_jobs)


def test_review_skip(qapp, window):
    answer_reviews(window, first=lambda w: w.results.tiles[0].keepToggled.emit(0, False))
    window.settings.update(expected=17)
    scan(qapp, window)
    assert len(window.reviews) == 1
    assert window.session.stats.saved == len(window.reviews[0].items) - 1
    assert window.session.stats.skipped == 1
    assert wait_for(qapp, lambda: not window._raw_jobs)


def test_review_discard_saves_nothing(qapp, window, tmp_path):
    answer_reviews(window, "discard")
    window.settings.update(expected=17)
    scan(qapp, window)
    assert window.session.stats.saved == 0
    assert not list((tmp_path / "out" / "frames").glob("*.tif"))


def test_failed_save_keeps_the_scan(qapp, window, tmp_path, monkeypatch):
    """A full disk half way through a save: nothing is left behind, and trying again saves the same scan."""
    answer_reviews(window)
    real, calls = imageio.save_tiff, []

    def full_disk(path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(imageio, "save_tiff", full_disk)
    scan(qapp, window, until="error")
    out = tmp_path / "out"
    assert "No space left" in window.slab.caption.text()
    assert not list((out / "frames").glob("*.tif")) and not (out / "log.csv").exists()
    pending = window._pending
    assert pending is not None
    monkeypatch.setattr(imageio, "save_tiff", real)
    window._retry()
    assert wait_for(qapp, lambda: window.state == "waitswap")
    assert window._pending is None and window.session.stats.saved == len(pending.rows) >= 1
    assert len(list((out / "frames").glob("*.tif"))) == len(pending.rows)
    assert wait_for(qapp, lambda: not window._raw_jobs)
    assert [p.name for p in (out / "raw_scans").glob("*.tif")] == ["scan_001.tif"]


def test_failed_raw_scan_can_be_tried_again(qapp, window, tmp_path, monkeypatch):
    answer_reviews(window)
    real = type(window.session).save_raw

    def broken(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(type(window.session), "save_raw", broken)
    window.start_scan()
    assert wait_for(qapp, lambda: window.state == "error")
    assert window._raw_failures and "001" in window.slab.title.text()
    monkeypatch.setattr(type(window.session), "save_raw", real)
    window._retry()
    assert wait_for(qapp, lambda: not window._raw_jobs) and not window._raw_failures
    assert (tmp_path / "out" / "raw_scans" / "scan_001.tif").exists()


def test_folder_source_asks_for_a_folder(window):
    window.settings.update(mode=FOLDER, import_dir="")
    window.start_scan()
    assert window.state == "error" and "folder" in window.slab.title.text()
    window._dismiss_error()
    assert window.state == "ready"


def test_theme_follows_the_setting(window):
    for choice, dark in (("dark", True), ("light", False)):
        window.settings.theme = choice
        assert theme.tokens().dark is dark
    window.toggle_theme()
    assert window.settings.theme == "dark" and theme.tokens().dark


def test_settings_window_and_reset(qapp, window, monkeypatch):
    s = window.settings
    s.update(dpi=600, area_custom=True, dust=False)
    w = SettingsWindow(s, window)
    for i in range(6):
        w.show_page(i)
        w.grab()
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w._reset()
    assert s.scan == ScanSettings(mode=DEMO)


def test_damaged_settings_fall_back(tmp_path):
    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    store.setValue("ui", json.dumps({"dpi": 999999, "expected": "x", "region": [1, 2], "inset": 4, "new": True}))
    assert Settings(store).scan == ScanSettings(inset=4.0)
    store.setValue("ui", "{broken")
    assert Settings(store).scan == ScanSettings()


def test_damaged_session_opens(window, tmp_path):
    root = tmp_path / "old"
    root.mkdir()
    (root / "session.json").write_text("{broken", encoding="utf-8")
    window.open_session(root)
    assert window.state == "ready"
    assert len(list(root.glob("session.json.*.damaged"))) == 1
