"""Take the README's pictures of every window, with the demo scans.

    python tools/screenshots.py [OUT_DIR] [BEDS_DIR]        (default: docs, assets/demo)

Without OUT_DIR, only the pictures the README uses are kept.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QSettings  # noqa: E402

from polascan.gui.app import create_app  # noqa: E402
from polascan.gui.arrange import ArrangeWindow  # noqa: E402
from polascan.gui.settings import DEMO, Settings  # noqa: E402
from polascan.gui.settings_window import SettingsWindow  # noqa: E402
from polascan.gui.window import MainWindow  # noqa: E402
from polascan.scanner import DemoSource  # noqa: E402
from polascan.scanner import demo  # noqa: E402

SIZE = (1360, 860)
DOCS = ROOT / "docs"
IN_README = ("saved", "review-dark", "arrange")
DAYS = (("2026-07-04", "By the lake"), ("2026-07-05", "Long drive"), ("2026-07-06", ""))


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2:  # sharper copies of the same scans
        demo.BEDS = Path(sys.argv[2])
    app = create_app()

    def until(done, seconds=60):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)

    def shoot(widget, name, settle=0.5):
        until(lambda: False, settle)  # let the animations finish
        if out != DOCS or name in IN_README:
            widget.grab().save(str(out / f"{name}.webp"), quality=88)
            print(out / f"{name}.webp")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = Settings(QSettings(str(Path(tmp) / "s.ini"), QSettings.IniFormat))
        settings.sounds = False
        settings.theme = "light"
        settings.update(mode=DEMO)
        w = MainWindow(settings)
        w._source = lambda s: DemoSource(delay=0.6)
        w.resize(*SIZE)
        w.show()
        shoot(w, "start")
        w.open_session(Path(tmp) / "Summer")
        shoot(w, "ready")
        w.start_scan()
        shoot(w, "scanning", settle=0.45)
        until(lambda: w.state != "busy")
        if w.state == "review":
            shoot(w, "review")
            w.finish_review("accept")
        until(lambda: w.state == "waitswap")
        shoot(w, "saved")
        settings.theme = "dark"
        shoot(w, "saved-dark")
        settings.update(expected=7)
        w.start_scan()
        until(lambda: w.state in ("review", "error"))
        shoot(w, "review-dark")
        settings.theme = "light"
        w.finish_review("accept")
        until(lambda: w.state == "waitswap")
        settings.update(expected=0)
        w.start_scan()
        until(lambda: w.state == "waitswap" and not w._raw_jobs)
        a = ArrangeWindow(w.session.root)
        a.resize(*SIZE)
        until(lambda: len(a.pixmaps) == a.grid.count(), 30)
        for i, item in enumerate(a.items()):
            item.day, item.note = DAYS[i * len(DAYS) // a.grid.count()]
        a._refresh_days()
        a._selection_changed()
        a.show()
        shoot(a, "arrange")
        a.close()
        dialog = SettingsWindow(settings, w)
        dialog.show()
        for i, name in enumerate(("general", "scanner", "crops", "files", "keyboard", "about")):
            dialog.show_page(i)
            shoot(dialog, f"settings-{name}")
        w._fail("These couldn't be saved.", "No space left on device. The scan is still here, so fix that and try "
                                            "again.", lambda: None, "details")
        shoot(w, "error")
        w.close()


if __name__ == "__main__":
    main()
