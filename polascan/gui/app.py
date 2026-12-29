"""Starts the app."""

from __future__ import annotations

import logging
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from .. import logs
from . import theme
from .settings import DEMO, Settings
from .window import MainWindow

log = logging.getLogger(__name__)


def create_app() -> QApplication:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("PolaScan")
    app.setStyle("Fusion")
    theme.load_fonts()
    app.setFont(theme.font(13))
    app.setWindowIcon(QIcon(str(theme.ASSETS / "polascan.png")))
    return app


def _report_crashes():
    """Without this, an unexpected error in a windowed app disappears without a word."""
    showing = False

    def report(kind, error, tb):
        nonlocal showing
        text = "".join(traceback.format_exception(kind, error, tb))
        log.critical("unexpected error\n%s", text)
        if sys.stderr is not None:
            sys.stderr.write(text)
        if showing:  # one at a time, or a repeating error would bury the screen in windows
            return
        showing = True
        box = QMessageBox(QMessageBox.Critical, "PolaScan", "Something unexpected went wrong.")
        box.setInformativeText("What you've saved is safe. You can keep going, but it's best to close PolaScan and "
                               "open it again.")
        box.setDetailedText(text)
        box.exec()
        showing = False

    sys.excepthook = report


def run() -> int:
    if "--selftest" in sys.argv:
        return selftest(Path(sys.argv[sys.argv.index("--selftest") + 1]))
    logs.start()
    if sys.platform == "win32":  # its own icon on the taskbar, not Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("omuo.polascan")
    app = create_app()
    _report_crashes()
    window = MainWindow()
    window.show()
    return app.exec()


def selftest(out: Path) -> int:
    """Take one demo scan from start to finish and write what happened to OUT/selftest.txt. Used on built apps."""
    out.mkdir(parents=True, exist_ok=True)
    try:
        app = create_app()
        settings = Settings(QSettings(str(out / "selftest.ini"), QSettings.IniFormat))
        settings.sounds = False
        settings.update(mode=DEMO)
        w = MainWindow(settings)
        w.auto_review = lambda window: window.finish_review("accept")
        w.open_session(out)
        w.start_scan()
        end = time.monotonic() + 180
        while (w.state not in ("waitswap", "error") or w._raw_jobs) and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)
        ok = w.state == "waitswap" and w.session.stats.saved > 0
        message = f"{'OK' if ok else 'FAIL'} state={w.state} saved={w.session.stats.saved}\n{w.slab.title.text()}"
    except Exception:
        ok, message = False, traceback.format_exc()
    (out / "selftest.txt").write_text(message, encoding="utf-8")
    return 0 if ok else 1
