"""The card with what changes from batch to batch: where scans come from, what's behind the prints, how many."""

from __future__ import annotations

from PySide6.QtCore import QThreadPool, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QFileDialog, QFrame, QLineEdit, QVBoxLayout, QWidget

from .jobs import Job
from .settings import FOLDER, SCANNER, Settings
from .theme import font
from .widgets import Segmented, Stepper, card, form_row, icon_button, row


def _find_scanners(_cancel, _progress):
    from ..scanner.wia import list_devices  # Windows only
    return list_devices()


class ScanPanel(QWidget):
    more = Signal()  # open the settings window

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._search: Job | None = None

        self.source = Segmented(["Scanner", "Folder", "Demo"], "Source")
        self.source.setToolTip("Scanner: scan straight from here. Folder: use the files another scanning app saves. "
                               "Demo: made-up scans, to try things out.")
        self.device = QComboBox()
        self.device.setFont(font(13, 500))
        self.device.setAccessibleName("Scanner")
        self.device.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.device.setMinimumContentsLength(8)
        refresh = icon_button("refresh", "Look for scanners again")
        refresh.clicked.connect(self.find_scanners)
        self.folder = QLineEdit()
        self.folder.setFont(font(13, 500))
        self.folder.setAccessibleName("Folder to watch")
        self.folder.setPlaceholderText("Where new scans are saved")
        browse = icon_button("folder", "Choose the folder")
        browse.clicked.connect(self._browse)
        self.background = Segmented(["White lid", "Black paper"], "Background")
        self.background.setToolTip("What the scanner sees behind the prints. Black paper on top of them makes white "
                                   "frames easiest to find.")
        self.expected = Stepper(0, 30, "Auto", "Polaroids per scan")
        self.expected.setToolTip("How many Polaroids are on the glass. If a different number is found, you get to "
                                 "check the scan. Auto doesn't count.")
        more = icon_button("settings", "More settings (Ctrl+,)")
        more.clicked.connect(self.more)

        frame, lay = card(10)
        lay.addWidget(form_row("Source", self.source))
        self._device_row = form_row("Scanner", row(self.device, refresh, spacing=2))
        self._folder_row = form_row("Folder", row(self.folder, browse, spacing=2))
        lay.addWidget(self._device_row)
        lay.addWidget(self._folder_row)
        lay.addWidget(form_row("Behind them", self.background))
        lay.addWidget(form_row("Per scan", row(self.expected, more)))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        self.frame: QFrame = frame

        self.source.currentIndexChanged.connect(lambda i: settings.update(mode=i))
        self.device.activated.connect(lambda _: settings.update(device_id=self.device.currentData()))
        self.folder.editingFinished.connect(lambda: settings.update(import_dir=self.folder.text().strip()))
        self.background.currentIndexChanged.connect(
            lambda i: settings.update(background="dark" if i == 1 else "light"))
        self.expected.valueChanged.connect(lambda n: settings.update(expected=n))
        settings.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        s = self.settings.scan
        self.source.setCurrentIndex(s.mode, animate=self.isVisible())
        self.background.setCurrentIndex(1 if s.background == "dark" else 0, animate=self.isVisible())
        self.expected.setValue(s.expected)
        if self.folder.text() != s.import_dir:
            self.folder.setText(s.import_dir)
        self._device_row.setVisible(s.mode == SCANNER)
        self._folder_row.setVisible(s.mode == FOLDER)
        if self.isVisible():
            self._look_once()

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        self._look_once()

    def _look_once(self):
        if self.settings.scan.mode == SCANNER and self.device.count() == 0:
            QTimer.singleShot(0, self.find_scanners)

    def _browse(self):
        chosen = QFileDialog.getExistingDirectory(self, "Folder where new scans are saved", self.folder.text())
        if chosen:
            self.folder.setText(chosen)
            self.settings.update(import_dir=chosen)

    # ------------------------------------------------------------------ scanners

    def find_scanners(self):
        """Look in the background, because a sleeping scanner can hold Windows up for a while."""
        if self._search is not None:
            return
        self._only_item("Looking for scanners…")
        self._search = Job(_find_scanners)
        self._search.signals.done.connect(self._found)
        self._search.signals.failed.connect(lambda e, _tb: self._not_found(e))
        QThreadPool.globalInstance().start(self._search)

    def _only_item(self, text: str):
        self.device.clear()
        self.device.addItem(text, None)

    def _not_found(self, error: Exception):
        self._search = None
        self._only_item("Scanning from here needs Windows" if isinstance(error, ImportError) else
                        "Windows can't list the scanners")
        self.device.setToolTip(str(error))

    def _found(self, devices):
        self._search = None
        self.device.setToolTip("")
        if not devices:
            self._only_item("No scanner found")
            return
        self.device.clear()
        for d in devices:
            self.device.addItem(f"{d.name}  ·  {'USB' if d.is_usb else d.port or 'network'}", d.device_id)
        known = self.device.findData(self.settings.scan.device_id)
        self.device.setCurrentIndex(max(0, known))
        if known < 0:  # the best match, so the scanner that's shown is the one that's used
            self.settings.update(device_id=self.device.currentData())
