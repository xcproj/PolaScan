"""The main window and the flow through it: scan, check if needed, save, swap the photos, scan again.

    sidebar          the scan                             the Polaroids found on it
    New session      ┌─────────────────────────────┐      ┌ preview ┐  1 of 6
    Arrange          │                             │      tiles
    147 Polaroids    │   outlines and numbers      │
    Scan 012         │                             │      ┌ the slab: what to do next      ( Scan ) ┐
    Settings         └─────────────────────────────┘      └─────────────────────────────────────────┘
"""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QFileDialog, QHBoxLayout, QMainWindow,
                               QMessageBox, QScrollArea, QVBoxLayout, QWidget)

from ..debug import save_debug
from ..formats import load_formats
from ..pipeline import Pipeline, ScanResult, apply_review
from ..scanner import DemoSource, FolderImportSource, ScannerError
from ..scanner.base import ScanImage, ScanSource
from ..session import Session, read_json
from . import system, theme
from .canvas import ScanView, to_qpixmap
from .jobs import Job
from .results import Results
from .review import Overlay
from .scan_panel import ScanPanel
from .settings import DEMO, EXPORT_KINDS, FOLDER, SCANNER, ScanSettings, Settings
from .sidebar import HistoryEntry, Sidebar, plural
from .slab import Slab
from .widgets import Toggle, icon_button, label, pill, recolour_icons

log = logging.getLogger(__name__)

PREVIEW_SIDE = 2600  # px, the scan as shown on the canvas
THUMB_SIDE = 480
HISTORY_LENGTH = 12  # scans of this run whose pictures stay in memory

ERROR_HINTS = {
    "not_found": "Is the scanner switched on and plugged in by USB?",
    "offline": "Is the scanner switched on and plugged in by USB?",
    "busy": "Give it a moment, then try again.",
    "warming_up": "Try again in a few seconds.",
    "cover_open": "Close the lid, then try again.",
}


@dataclass(eq=False)
class PendingScan:
    """A finished scan on its way to the disk. It is kept until everything is saved, so a failed save can be tried
    again without scanning again."""
    scan: ScanImage
    result: ScanResult
    settings: ScanSettings  # as they were when the scan started
    source: ScanSource
    session: Session
    number: int | None = None
    rows: list[dict] | None = None  # the log rows, once the crops are saved


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings | None = None):
        super().__init__()
        self.setWindowTitle("PolaScan")
        self.setMinimumSize(1120, 720)
        self.settings = settings or Settings()
        self.pool = QThreadPool.globalInstance()
        self.session: Session | None = None
        self.state = "nosession"
        self.formats = load_formats()
        self.overlay: Overlay | None = None
        self.history: list[HistoryEntry] = []
        self.auto_review = None  # called with the window when a review starts (self-test and tests)
        self.error_details = ""
        self._pending: PendingScan | None = None
        self._job: Job | None = None
        self._raw_jobs: set[Job] = set()
        self._raw_failures: list[PendingScan] = []
        self._retry = None  # what the Retry button does
        self._viewing: HistoryEntry | None = None  # an older scan that's being looked at
        self._finished: tuple[Path, int, str] | None = None  # folder, count and summary after Finish
        self._thumbs: list[tuple] = []
        self._scan_started = 0.0
        self._scan_seconds: float | None = None
        self._closing = False
        self._arrange = None
        self._settings_window = None
        self._icon_folder = tempfile.TemporaryDirectory(prefix="polascan-icons-")

        self._build()
        self._restore_geometry()
        self.settings.changed.connect(self._settings_changed)
        self.settings.theme_changed.connect(self.apply_theme)
        QGuiApplication.styleHints().colorSchemeChanged.connect(lambda _: self.apply_theme())
        self.apply_theme()
        self._set_state("nosession")

    # ================================================================== building

    def _build(self):
        self.page = QWidget()
        self.page.setObjectName("page")
        self.page.setFocusPolicy(Qt.ClickFocus)
        self.sidebar = Sidebar()
        root = QHBoxLayout(self.page)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.sidebar)
        root.addLayout(self._build_work(), 1)
        root.addWidget(self._build_column())
        self.setCentralWidget(self.page)
        self.page.setFocus()

        side = self.sidebar
        side.new.clicked.connect(lambda: self.choose_session())
        side.arrange.clicked.connect(lambda: self.open_arrange())
        side.open.clicked.connect(self.open_folder)
        side.finish.clicked.connect(self.finish_session)
        side.settings.clicked.connect(self.open_settings)
        side.theme.clicked.connect(self.toggle_theme)
        side.entry_clicked.connect(self.show_history_entry)

        for keys, action in (
                (Qt.Key_Space, self._space), (Qt.Key_Return, self._enter), (Qt.Key_Enter, self._enter),
                (Qt.Key_Escape, self.stop), (Qt.Key_Left, lambda: self.results.step(-1)),
                (Qt.Key_Right, lambda: self.results.step(1)), ("Ctrl+0", self.view.fit),
                ("Ctrl+N", lambda: self.choose_session()), ("Ctrl+E", lambda: self.open_arrange()),
                ("Ctrl+,", self.open_settings)):
            QShortcut(QKeySequence(keys), self, action)
        self._clock = QTimer(self)
        self._clock.setInterval(250)
        self._clock.timeout.connect(self._tick)

    def _build_work(self) -> QVBoxLayout:
        self.work_title = label("", 16, 640)
        self.work_info = label("", 13, 450, "soft")
        self.dust_button = pill("Dust", checkable=True)
        self.dust_button.setToolTip("Show a ring around every speck that was filled")
        self.dust_button.setChecked(self.settings.show_dust)
        self.dust_button.toggled.connect(lambda on: setattr(self.settings, "show_dust", on))
        fit = icon_button("fit", "Fit the scan in the window (Ctrl+0)")

        add = pill("Add", "plus")
        add.setToolTip("Add a Polaroid that was missed. Puts a new outline in the middle. Drag its corners into place.")
        add.clicked.connect(self._add_polaroid)
        skip = pill("Skip", "close")
        skip.setToolTip("Don't save the selected Polaroid")
        skip.clicked.connect(self._skip_polaroid)
        self.snap = Toggle("Snap to edges")
        self.snap.setChecked(True)
        self.snap.setToolTip("After you move a corner, settle it on the Polaroid's real edge")
        self.review_tools = QWidget()
        tools = QHBoxLayout(self.review_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(8)
        for w in (add, skip, self.snap, label("Snap to edges", 13, 500, "field")):
            tools.addWidget(w)

        bar = QHBoxLayout()
        bar.setContentsMargins(6, 0, 0, 0)
        bar.setSpacing(10)
        bar.addWidget(self.work_title)
        bar.addWidget(self.work_info)
        bar.addStretch(1)
        bar.addWidget(self.review_tools)
        bar.addWidget(self.dust_button)
        bar.addWidget(fit)
        self.view = ScanView()
        fit.clicked.connect(self.view.fit)
        self.fit_button = fit
        self.hint = label("", 13, 450, "soft")
        self.hint.setContentsMargins(6, 0, 0, 0)
        v = QVBoxLayout()
        v.setContentsMargins(8, 14, 10, 14)
        v.setSpacing(8)
        v.addLayout(bar)
        v.addWidget(self.view, 1)
        v.addWidget(self.hint)
        return v

    def _build_column(self) -> QWidget:
        self.panel = ScanPanel(self.settings)
        self.panel.more.connect(self.open_settings)
        self.results = Results()
        self.results.selected.connect(lambda i: self.select(i, focus=True))
        self.results.keep_toggled.connect(self._keep_toggled)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        lay.addWidget(self.panel)
        lay.addWidget(self.results, 1)
        lay.addStretch(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFocusPolicy(Qt.NoFocus)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(body)

        s = self.slab = Slab()
        s.add("scan", "Scan", self.start_scan, primary=True, key="Space")
        s.add("swapped", "Swapped", self.start_scan, primary=True, key="Space")
        s.add("stop", "Stop", self.stop, primary=True, key="Esc")
        s.add("save", "Save", lambda: self.finish_review("accept"), primary=True, key="Enter")
        s.add("retry", "Try again", lambda: self._retry and self._retry(), primary=True)
        s.add("resume", "Resume", lambda: self.choose_session(self.settings.last_folder), primary=True)
        s.add("choose", "Choose folder", lambda: self.choose_session(), primary=True)
        s.add("finish", "Finish", self.finish_session)
        s.add("again", "Scan again", self.start_scan)
        s.add("discard", "Discard", lambda: self.finish_review("discard"))
        s.add("rescan", "Rescan", lambda: self.finish_review("rescan"))
        s.add("details", "Details", self._show_details)
        s.add("dismiss", "Dismiss", self._dismiss_error)
        s.add("new", "New session", lambda: self.choose_session())
        s.add("folder", "Open folder", self.open_folder)

        column = QWidget()
        column.setFixedWidth(410)
        v = QVBoxLayout(column)
        v.setContentsMargins(6, 14, 16, 14)
        v.setSpacing(12)
        v.addWidget(scroll, 1)
        v.addWidget(self.slab)
        return column

    # ================================================================== look

    def apply_theme(self):
        choice = self.settings.theme
        if choice == "system":
            choice = "dark" if QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"
        t = theme.set_dark(choice == "dark")
        app = QApplication.instance()
        app.setPalette(theme.palette(t))
        app.setStyleSheet(theme.stylesheet(t, Path(self._icon_folder.name)))
        self.sidebar.theme.setProperty("icon_name", "sun" if t.dark else "moon")
        recolour_icons(self)
        system.paint_title_bar(self, t.bg, t.dark)
        for window in (self._arrange, self._settings_window):
            if window is not None:
                window.restyle()
        for w in app.allWidgets():
            w.update()

    def toggle_theme(self):
        self.settings.theme = "light" if theme.tokens().dark else "dark"

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        system.paint_title_bar(self, theme.tokens().bg, theme.tokens().dark)

    def _restore_geometry(self):
        saved = self.settings.store.value("geometry")
        if not (saved and self.restoreGeometry(saved)):
            room = self.screen().availableGeometry()
            self.resize(min(1480, room.width() - 60), min(940, room.height() - 60))

    def _settings_changed(self):
        if self.overlay is not None:
            self.overlay.show_dust(self.settings.show_dust)
        self.dust_button.setChecked(self.settings.show_dust)
        if self.state == "ready":
            self._set_state("ready")

    def _chime(self, kind: str):
        if self.settings.sounds:
            system.chime(kind)
        QApplication.alert(self, 0)

    # ================================================================== state and the slab

    def _set_state(self, state: str, title="", caption="", figure="", actions: tuple[str, ...] = ()):
        """Every change of state goes through here. Without words, the state's usual ones are used."""
        self.state = state
        busy, idle = state == "busy", state in ("ready", "waitswap")
        if not title:
            title, caption, figure, actions = {"nosession": self._words_nosession, "ready": self._words_ready}[state]()
        finished = state == "nosession" and self._finished is not None
        self.slab.set_flood(theme.STATE_FLOOD["finished" if finished else state])
        self.slab.say(title, caption, figure)
        self.slab.show_actions(*actions)
        self.slab.progress.setVisible(busy)
        self.panel.setEnabled(not busy and state != "review")
        # after a scan the Polaroids matter more than the setup, which is a click away in the settings
        self.panel.setVisible(state in ("nosession", "ready") or not self.view.has_image())
        self.sidebar.new.setEnabled(not busy and state != "review")
        self.sidebar.open.setEnabled(self.session is not None or finished)
        self.sidebar.finish.setEnabled(self.session is not None and idle)
        self.review_tools.setVisible(state == "review")
        self.view.set_scanning(busy)
        if not busy:
            self._clock.stop()
        self._refresh_work()
        self._refresh_sidebar()
        self.page.setFocus()  # so Space means "do the next thing", whatever was used last

    def _words_nosession(self):
        if self._finished:
            _folder, count, summary = self._finished
            return "All done.", summary, str(count), ("choose", "folder")
        last = Path(self.settings.last_folder) if self.settings.last_folder else None
        if last and (last / "session.json").is_file():
            saved, scans = _peek(last)
            return "Pick up where you left off?", f"{last.name}, {plural(scans, 'scan')} so far.", str(saved), \
                ("resume", "new")
        return "Where should your Polaroids go?", ("Pick a folder. If you pick one you used before, it carries on "
                                                   "from there."), "", ("choose",)

    def _words_ready(self):
        s = self.settings.scan
        actions = ("scan", "finish") if self.session and self.session.stats.scans else ("scan",)
        self.slab["scan"].setText("Watch" if s.mode == FOLDER else "Scan")
        if s.mode == FOLDER:
            folder = Path(s.import_dir).name if s.import_dir else "the folder you pick above"
            return "Press Watch, then scan with your scanning app.", f"New files in {folder} are picked up.", "", actions
        if s.mode == DEMO:
            what = "with some real Polaroids" if s.background == "light" else "with some made-up Polaroids"
            return f"Press Scan to try it {what}.", "You don't need a scanner for this.", "", actions
        cover = "close the lid" if s.background == "light" else "put the black paper on top and close the lid"
        return f"Lay your Polaroids face down, any way round, and {cover}.", \
            "Keep them a few millimetres away from the edges of the glass.", "", actions

    def _refresh_work(self):
        if self._finished:
            self.view.set_empty("All done", "Everything is saved in the session's folder.")
        elif self.session is None:
            self.view.set_empty("A handful of Polaroids at once", "Put them on the glass, any way round.")
        else:
            self.view.set_empty("Ready when you are")
        shown = self.view.has_image()
        self.fit_button.setVisible(shown)
        self.dust_button.setVisible(shown and self.overlay is not None and self.overlay.dust_count > 0)
        if not shown:
            self.work_title.setText("")
            self.work_info.setText("")
        self.hint.setText(
            "" if not shown else
            "Drag the white corners to fix a frame, the blue ones to fix the photo. The check on a tile skips it."
            if self.state == "review" else "Scroll to zoom, drag to move, double-click to fit.")

    def _refresh_sidebar(self):
        self.sidebar.show_session(self.session, len(self._raw_jobs))

    def _press_focused(self) -> bool:
        """Buttons only take focus from the Tab key, so a focused one is what the keyboard means."""
        w = QApplication.focusWidget()
        if isinstance(w, QAbstractButton) and w.isEnabled():
            w.click()
            return True
        if isinstance(w, QComboBox):
            w.showPopup()
            return True
        return False

    def _space(self):
        if not self._press_focused() and self.state in ("ready", "waitswap"):
            self.start_scan()

    def _enter(self):
        if not self._press_focused():
            self.finish_review("accept")

    # ================================================================== jobs

    def _run(self, fn, done, failed, *args):
        """Run fn(cancel, progress, *args) in the background as the one thing the app is busy with."""
        job = self._job = Job(fn, *args)

        def finished(callback, *result):
            self._job = None
            callback(*result)

        job.signals.progress.connect(self._progress)
        job.signals.done.connect(lambda result: finished(done, result))
        job.signals.failed.connect(lambda e, tb: finished(failed, e, tb))
        self.pool.start(job)

    def _busy(self, title: str, stoppable=False):
        self._scan_seconds = None
        self._set_state("busy", title, actions=("stop",) if stoppable else ())
        self.slab.progress.set_fraction(None)

    def _progress(self, message: str):
        if self.state != "busy" or (self._job and self._job.cancel.is_set()):
            return
        self.slab.title.setText(message.replace(" ...", "…").replace("...", "…"))
        if message.startswith("Finding"):  # the scanner is done
            self._clock.stop()
            self.slab.set_figure("")
            self.slab.set_caption("")
            self.slab.progress.set_fraction(None)

    def _tick(self):
        elapsed = time.monotonic() - self._scan_started
        self.slab.set_figure(f"{int(elapsed) // 60}:{int(elapsed) % 60:02d}")
        if self._scan_seconds:
            left = self._scan_seconds - elapsed
            self.slab.set_caption(f"About {_duration(left)} left." if left > 5 else "Almost there.")
            self.slab.progress.set_fraction(min(0.97, elapsed / self._scan_seconds))

    def _fail(self, title: str, caption: str, retry, details: str = "", actions=()):
        self.error_details = details
        self._retry = retry
        self._chime("error")
        buttons = (("retry",) if retry else ()) + tuple(actions) + ("dismiss",) + (("details",) if details else ())
        self._set_state("error", title, caption, actions=buttons)

    def _dismiss_error(self):
        if self._pending is not None:
            sure = QMessageBox.question(self, "Not saved yet", "This scan isn't saved. Throw it away?")
            if sure != QMessageBox.Yes:
                return
            self._pending = None
            self._clear_scan()
        self._raw_failures.clear()
        self._retry = None
        self._set_state("ready" if self.session else "nosession")

    def _show_details(self):
        box = QMessageBox(QMessageBox.Warning, "Details", "This is what went wrong, in the computer's own words.",
                          QMessageBox.Ok, self)
        box.setInformativeText("It's in the log too: Settings, About, Logs.")
        box.setDetailedText(self.error_details)
        box.exec()

    # ================================================================== session

    def choose_session(self, folder: str | Path | None = None):
        if self.state in ("busy", "review") or not self._nothing_unsaved():
            return
        if not folder:
            start = self.settings.last_folder or str(Path.home() / "Pictures")
            folder = QFileDialog.getExistingDirectory(
                self, "Folder for this session (one you used before carries on)", start)
        if folder:
            self.open_session(folder)

    def open_session(self, folder: str | Path):
        try:
            session = Session(folder)
        except OSError as e:
            log.exception("could not open %s", folder)
            self._fail("That folder can't be used.", f"{e.strerror or e}. Pick another one.", None)
            self.slab.show_actions("choose", "dismiss")
            return
        self.session = session
        self.settings.last_folder = str(folder)
        if session.resumed and session.state.settings:
            self.settings.replace(ScanSettings.from_dict(session.state.settings))
        self.formats = load_formats(session.root, theme.ASSETS.parent)
        self._finished = None
        self.history.clear()
        self._clear_scan()
        self.sidebar.show_history(self.history, None)
        self._set_state("ready")

    def finish_session(self):
        if self.session is None or self.state not in ("ready", "waitswap"):
            return
        self._wait_for_raw()
        if self._raw_failures:
            self._raw_failed()
            return
        self._remember_settings()
        s, total = self.session.stats, self.session.state.totals.get("saved", 0)
        bits = [f"{plural(s.saved, 'Polaroid')} from {plural(s.scans, 'scan')}"]
        if s.reviewed:
            bits.append(f"{s.reviewed} checked by you")
        if s.skipped:
            bits.append(f"{s.skipped} skipped")
        summary = ", ".join(bits) + "."
        if total > s.saved:
            summary += f" That makes {total:,} in {self.session.root.name}."
        self._finished = (self.session.root, s.saved, summary)
        self.session = None
        self.history.clear()
        self._clear_scan()
        self.sidebar.show_history(self.history, None)
        self._set_state("nosession")
        self._chime("done")

    def _remember_settings(self):
        if self.session is not None:
            try:
                self.session.update_settings(self.settings.scan.to_dict())
            except OSError:
                log.exception("could not save the session's settings")

    def _folder(self) -> Path | None:
        return self.session.root if self.session else self._finished[0] if self._finished else None

    def open_folder(self):
        folder = self._folder()
        if folder and not system.open_folder(folder):
            QMessageBox.information(self, "Open folder", f"The folder can't be opened:\n{folder}")

    def open_settings(self):
        from .settings_window import SettingsWindow
        if self._settings_window is None:
            self._settings_window = SettingsWindow(self.settings, self)
        self._settings_window.refresh()
        self._settings_window.show()
        self._settings_window.raise_()
        self._settings_window.activateWindow()

    def open_arrange(self, folder: str | Path | None = None):
        from .arrange import ArrangeWindow
        root = Path(folder) if folder else self._folder()
        if root is None or not any((root / "frames").glob("*.tif")):
            chosen = QFileDialog.getExistingDirectory(self, "Session to arrange", self.settings.last_folder)
            if not chosen:
                return
            root = Path(chosen)
            if not any((root / "frames").glob("*.tif")):
                QMessageBox.information(self, "Arrange", "There are no Polaroids in that folder yet. Pick a folder "
                                                         "PolaScan has saved some in.")
                return
        if self._arrange is not None and self._arrange.isVisible():
            if self._arrange.root == root:
                self._arrange.raise_()
                self._arrange.activateWindow()
                return
            self._arrange.close()
        self._arrange = ArrangeWindow(root)
        self._arrange.show()

    # ================================================================== scanning

    def _source(self, s: ScanSettings) -> ScanSource:
        if s.mode == SCANNER:
            from ..scanner.wia import WiaSource
            return WiaSource(s.device_id, s.dpi, tuple(s.region) if s.area_custom else None)
        if s.mode == FOLDER:
            if not s.import_dir:
                raise ScannerError("no_folder", "Which folder do your scans go in? Pick it above, then press Watch.")
            return FolderImportSource(s.import_dir, self.session.state.imported_files)
        return DemoSource(background=s.background)

    def start_scan(self):
        if self.session is None or self.state not in ("ready", "waitswap", "error") or self._pending is not None:
            return
        self._remember_settings()
        settings = self.settings.scan
        try:
            source = self._source(settings)
        except ScannerError as e:
            self._fail(str(e), "", None)
            return
        self._viewing = None
        self.sidebar.mark(self.history, None)
        self._clear_scan()
        self._busy("Waiting for a new scan…" if source.waits_for_user else "Scanning…", stoppable=True)
        self._scan_seconds = self.settings.scan_seconds() if settings.mode == SCANNER else None
        self._scan_started = time.monotonic()
        self._tick()
        self._clock.start()
        self._run(_scan_and_find, lambda r: self._scanned(PendingScan(*r, settings, source, self.session)),
                  self._scan_failed, source, settings, self.formats)

    def _scan_failed(self, e: Exception, tb: str):
        if isinstance(e, ScannerError) and e.kind == "cancelled":
            *_words, actions = self._words_ready()
            self._set_state("ready", "Stopped.", "Nothing was saved.", actions=actions)
            return
        log.error("scan failed: %s\n%s", e, tb)
        known = isinstance(e, ScannerError)
        self._fail(str(e) if known else "The scan didn't work.",
                   ERROR_HINTS.get(e.kind, "") if known else f"{type(e).__name__}: {e}",
                   self.start_scan if not known or e.retryable else None, "" if known else tb)

    def stop(self):
        if self.state == "busy" and self._job is not None and self.slab["stop"].isVisible():
            self._job.cancel.set()
            self._clock.stop()
            self.slab.say("Stopping…", "The scanner finishes the pass it's on first."
                          if self.settings.scan.mode == SCANNER else "")
            self.slab.show_actions()

    def _scanned(self, pending: PendingScan):
        seconds = pending.scan.meta.get("scan_s")
        if seconds:
            self.settings.remember_scan_seconds(seconds)
        self._pending = pending
        threshold = pending.settings.threshold
        if pending.result.needs_review(threshold):
            self._start_review(pending.result.review_reasons(threshold))
        else:
            self._show_result(pending.result)
            self._save()

    # ================================================================== checking a scan

    def _start_review(self, reasons: list[str]):
        result = self._pending.result
        self._show_result(result, editable=True)
        flagged = [i for i in range(len(self.overlay.items)) if self.overlay.status_colour(i) == theme.WARN]
        n = len(result.detections)
        if flagged:
            title = f"Check {len(flagged)} of {plural(n, 'Polaroid')}." if n > 1 else "Check this Polaroid."
        elif n == 0:
            title = "No Polaroids found. Add them by hand, or rescan."
        else:
            title = "Check this scan."
        shown = [_sentence(r) for r in reasons[:3]]
        if len(reasons) > 3:
            shown.append(f"And {len(reasons) - 3} more.")
        self._set_state("review", title, "\n".join(shown), actions=("save", "discard", "rescan"))
        self.select(flagged[0] if flagged else 0)
        self._chime("attention")
        if self.auto_review:
            QTimer.singleShot(0, lambda: self.auto_review(self))

    def _add_polaroid(self):
        if self.state == "review":
            i = self.overlay.add()
            self.results.rebuild()
            self.select(i)

    def _skip_polaroid(self):
        i = self.results.current
        if self.state == "review" and i >= 0:
            self.overlay.remove(i)
            self.results.rebuild()
            self.select(min(i, len(self.overlay.items) - 1))

    def _keep_toggled(self, i: int, keep: bool):
        if self.overlay is not None:
            self.overlay.set_keep(i, keep)
            self.select(i)

    def finish_review(self, action: str):
        """`action` is "accept", "discard" or "rescan"."""
        if self.state != "review" or self._pending is None:
            return
        pending, items = self._pending, self.overlay.items
        if action == "accept" and self.overlay.edited:
            self._busy("Applying your changes…")
            self._run(_apply_edits, self._edits_applied, self._edits_failed, pending, list(items), self.formats,
                      self.snap.isChecked())
        elif action == "accept":
            for item in items:
                d = pending.result.detections[item.index]
                d.keep = item.keep
                d.metrics["reviewed"] = True
            self._save()
        elif action == "discard":
            self._pending = None
            if pending.scan.source_file is not None:  # don't pick the same file up again
                self.session.mark_imported(pending.scan.source_file)
            self._clear_scan()
            self._set_state("waitswap", "Scan discarded.", "Nothing was saved. Swap the photos, or scan these again.",
                            actions=("swapped", "again", "finish"))
        else:
            self._pending = None
            self._set_state("ready")
            self.start_scan()

    def _edits_applied(self, result: ScanResult):
        self._pending.result = result
        self._start_review(["Your changes are in. Look at the new crops, then press Save"])

    def _edits_failed(self, e: Exception, tb: str):
        log.error("applying edits failed: %s\n%s", e, tb)
        self._fail("Those changes didn't work.", f"{type(e).__name__}: {e}",
                   lambda: self._start_review(["Back to how it was found"]), tb)

    # ================================================================== saving

    def _save(self):
        self._busy(f"Saving {plural(sum(d.keep for d in self._pending.result.detections), 'Polaroid')}…")
        self._run(_save_crops, lambda _: self._saved(), self._save_failed, self._pending)

    def _save_failed(self, e: Exception, tb: str):
        log.error("saving failed: %s\n%s", e, tb)
        self._fail("These couldn't be saved.", f"{getattr(e, 'strerror', None) or e}. The scan is still here, so fix "
                   "that and try again.", self._save, tb)

    def _saved(self):
        pending, self._pending = self._pending, None
        self._write_raw(pending)
        rows = pending.rows
        flagged = sum(1 for r in rows if r["flags"])
        self._remember_scan(pending)
        if rows:
            first, last = rows[0]["polaroid"], rows[-1]["polaroid"]
            caption = f"Saved #{first:04d}" + (f" to #{last:04d}" if last > first else "")
            caption += f", {flagged} with something to look at." if flagged else "."
        else:
            caption = "Nothing was saved from this one."
        title = ("Swap the photos and scan them, then press Swapped." if pending.source.waits_for_user else
                 "Swap the photos, then press Swapped.")
        self._set_state("waitswap", title, caption, str(len(rows)), ("swapped", "finish"))
        self._chime("done")
        if self._raw_failures:
            self._raw_failed()

    def _write_raw(self, pending: PendingScan):
        """Write the untouched scan in the background, while the photos are being swapped."""
        job = Job(_save_raw, pending)
        self._raw_jobs.add(job)

        def finished(failure: tuple | None = None):
            self._raw_jobs.discard(job)
            self._refresh_sidebar()
            if failure:
                log.error("raw scan %s not saved: %s\n%s", pending.number, *failure)
                self._raw_failures.append(pending)
                if self.state in ("ready", "waitswap") and not self._closing:
                    self._raw_failed()

        job.signals.done.connect(lambda _: finished())
        job.signals.failed.connect(lambda e, tb: finished((e, tb)))
        self.pool.start(job)

    def _raw_failed(self):
        names = ", ".join(f"{p.number:03d}" for p in self._raw_failures)
        self._fail(f"The full scan {names} couldn't be saved.", "The Polaroids from it are safe. Is the disk full?",
                   self._retry_raw)

    def _retry_raw(self):
        failed, self._raw_failures = self._raw_failures, []
        for pending in failed:
            self._write_raw(pending)
        self._set_state("waitswap", "Swap the photos, then press Swapped.", "Saving the full scan again.",
                        actions=("swapped", "finish"))

    def _wait_for_raw(self):
        """Raw scans are large; stay responsive while the last ones are written."""
        if not self._raw_jobs:
            return
        self._busy(f"Writing the last {plural(len(self._raw_jobs), 'scan')}…")
        while self._raw_jobs:
            QApplication.processEvents()
            time.sleep(0.02)

    # ================================================================== closing

    def _nothing_unsaved(self) -> bool:
        """Ask before losing a scan. True if there is nothing to lose, or it may go."""
        if self._pending is None and not self._raw_failures:
            return True
        sure = QMessageBox.question(self, "Not saved yet", "The last scan isn't completely saved. Leave it anyway?")
        if sure != QMessageBox.Yes:
            return False
        self._pending = None
        self._raw_failures.clear()
        return True

    def closeEvent(self, e):  # noqa: N802
        if self._closing:  # already on it, waiting for the last files
            e.ignore()
            return
        if self._job is not None and self._pending is None:
            if QMessageBox.question(self, "Quit", "It's still scanning. Quit anyway?") != QMessageBox.Yes:
                e.ignore()
                return
            if self._job is not None:
                self._job.cancel.set()
        if not self._nothing_unsaved():
            e.ignore()
            return
        self._closing = True
        self._wait_for_raw()
        self._remember_settings()
        self.settings.store.setValue("geometry", self.saveGeometry())
        if self._arrange is not None:
            self._arrange.close()
        super().closeEvent(e)

    # ================================================================== showing scans

    def _clear_scan(self):
        self.overlay = None
        self._thumbs = []
        self.view.set_image(None)
        self.results.show_scan(None)

    def _show(self, result: ScanResult, thumbs: list, title: str, info: str, editable=False, numbers=None):
        self._thumbs = thumbs
        self.view.set_image(result.preview)
        self.overlay = Overlay(self.view, result, self.settings.scan.threshold, editable, self.settings.show_dust)
        self.overlay.selected.connect(self._selected_on_canvas)
        self.overlay.changed.connect(self.results.refresh)
        self.results.show_scan(self.overlay, thumbs, numbers, self.formats)
        self.work_title.setText(title)
        self.work_info.setText(f"{info}  ·  {result.dpi:.0f} dpi")
        self.dust_button.setText(f"Dust  {self.overlay.dust_count:,}")
        self._refresh_work()
        self.select(0)

    def _show_result(self, result: ScanResult, editable=False):
        thumbs = [tuple(None if img is None else to_qpixmap(img, THUMB_SIDE) for img in (d.frame_img, d.photo_img))
                  for d in result.detections]
        self._show(result, thumbs, "New scan", f"{len(result.detections)} found", editable)

    def select(self, i: int, focus=False):
        self.results.select(i)
        if self.overlay is None or self.results.current < 0:
            return
        if self.overlay.current != i:
            self.overlay.select(i, focus)
        elif focus:
            self.view.focus_on(self.overlay.frame_rect(i))

    def _selected_on_canvas(self, i: int):
        if self.results.current != i:
            self.results.select(i)

    def _remember_scan(self, pending: PendingScan):
        kept = [i for i, d in enumerate(pending.result.detections) if d.keep]
        numbers = {i: int(r["polaroid"]) for i, r in zip(kept, pending.rows)}
        pending.result.debug = {}
        entry = HistoryEntry(pending.number, pending.result, self._thumbs, numbers,
                             any(r["flags"] for r in pending.rows))
        self.history.insert(0, entry)
        for old in self.history[HISTORY_LENGTH:]:  # its files are on disk; let go of the pictures
            old.result.preview = None
            old.thumbs = []
        selected = self.results.current
        self.sidebar.show_history(self.history, entry)
        self._show_entry(entry)
        self.select(max(0, selected))

    def show_history_entry(self, entry: HistoryEntry):
        if self.state in ("busy", "review", "error"):
            return
        if entry.result.preview is None:
            self.open_folder()
            return
        self._show_entry(entry)

    def _show_entry(self, entry: HistoryEntry):
        self._viewing = None if entry is self.history[0] else entry
        self._show(entry.result, entry.thumbs, entry.title, f"{len(entry.numbers)} saved", numbers=entry.numbers)
        self.sidebar.mark(self.history, entry)


# ---------------------------------------------------------------------------------------------- background work


def _scan_and_find(cancel, progress, source: ScanSource, settings: ScanSettings, formats):
    scan = source.scan(cancel, progress)
    progress("Finding the Polaroids…")
    started = time.perf_counter()
    result = Pipeline().run(scan.image, scan.dpi, settings.params(), formats, preview_max=PREVIEW_SIDE)
    result.debug["process_s"] = round(time.perf_counter() - started, 1)
    if scan.meta.get("dpi_assumed"):
        result.flags.append(f"the file doesn't say its resolution, so {scan.dpi:.0f} dpi was assumed")
    if cancel.is_set():
        raise ScannerError("cancelled", "Stopped")
    return scan, result


def _apply_edits(_cancel, _progress, pending: PendingScan, items, formats, snap: bool):
    return apply_review(pending.scan.image, pending.result, items, pending.settings.params(), formats, snap)


def _save_crops(_cancel, _progress, pending: PendingScan):
    """Each step is only done once, so this can be run again after it fails."""
    session, scan, result, s = pending.session, pending.scan, pending.result, pending.settings
    if pending.number is None:
        pending.number = session.claim_scan_number()
    suffix = Path(scan.source_file).suffix.lower() if scan.source_file else ".tif"
    raw_name = session.raw_path(pending.number, suffix).name
    if pending.rows is None:
        pending.rows = session.save_crops(pending.number, result, EXPORT_KINDS[s.export], raw_name)
    session.save_geometry(pending.number, result, raw_name,
                          {"source": scan.meta, "process_s": result.debug.get("process_s")})
    if scan.source_file is not None:  # never pick the same file up twice
        session.mark_imported(scan.source_file)
        pending.source.mark_done(scan)
    if s.debug:
        save_debug(session.debug, f"scan_{pending.number:03d}", result, s.threshold)
    for d in result.detections:  # the full-size crops are on disk now
        d.frame_img = d.photo_img = None
        d.dust_undo = {}


def _save_raw(_cancel, _progress, pending: PendingScan):
    scan = pending.scan
    pending.session.save_raw(pending.number, scan.image, scan.dpi, scan.source_file)
    pending.session.finish_scan()


# ---------------------------------------------------------------------------------------------- words


def _duration(seconds: float) -> str:
    return f"{round(seconds)} seconds" if seconds < 90 else f"{round(seconds / 60)} minutes"


def _sentence(text: str) -> str:
    text = text.replace(" - ", ", ").strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "?", "!")) else ".")


def _peek(root: Path) -> tuple[int, int]:
    """Polaroids and scans in a session, without opening it."""
    try:
        totals = (read_json(root / "session.json") or {}).get("totals", {})
        return int(totals.get("saved", 0)), int(totals.get("scans", 0))
    except (OSError, TypeError, ValueError, AttributeError):
        return 0, 0
