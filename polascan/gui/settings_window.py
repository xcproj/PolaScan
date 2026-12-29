"""The settings window. Everything applies straight away, so there is nothing to save."""

from __future__ import annotations

import platform

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QDialog, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QMessageBox,
                               QScrollArea, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from .. import __version__
from ..logs import log_folder
from . import system, theme
from .settings import THEMES, Settings
from .theme import font
from .widgets import Segmented, Toggle, card, label, nav_button, pill, recolour_icons, row

WEBSITE = "https://nikola.nyc/things/polascan"
SHORTCUTS = [
    ("Scan, or Swapped", "Space"), ("Stop", "Esc"), ("Save a scan you checked", "Enter"),
    ("Previous or next Polaroid", "←  →"), ("Fit the scan in the window", "Ctrl 0"), ("New session", "Ctrl N"),
    ("Arrange and export", "Ctrl E"), ("Settings", "Ctrl ,"), ("Move a Polaroid while arranging", "Ctrl ←  →"),
]


def _line() -> QFrame:
    line = QFrame()
    line.setObjectName("line")
    line.setFixedHeight(1)
    return line


class _Page(QScrollArea):
    """A titled page of cards."""

    def __init__(self, title: str):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        self.lay = QVBoxLayout(body)
        self.lay.setContentsMargins(26, 24, 26, 26)
        self.lay.setSpacing(14)
        self.lay.addWidget(label(title, 26, 660))
        self.lay.addStretch(1)
        self.setWidget(body)

    def add(self, widget: QWidget):
        self.lay.insertWidget(self.lay.count() - 1, widget)

    def add_card(self, *rows: QWidget):
        frame, lay = card(12)
        for i, r in enumerate(rows):
            if i:
                lay.addWidget(_line())
            lay.addWidget(r)
        self.add(frame)


def _setting(title: str, text: str, control: QWidget) -> QWidget:
    words = QWidget()
    lay = QVBoxLayout(words)
    lay.setContentsMargins(0, 2, 0, 2)
    lay.setSpacing(3)
    lay.addWidget(label(title, 14, 600))
    if text:
        lay.addWidget(label(text, 13, 450, "soft", wrap=True))
    control.setAccessibleName(title)
    box = row(words, control, spacing=20)
    box.layout().setAlignment(control, Qt.AlignVCenter)
    return box


def _toggle(value: bool, on_change) -> Toggle:
    t = Toggle()
    t.setChecked(value)
    t.toggled.connect(on_change)
    return t


def _spin(value, low, high, suffix: str, on_change, step=1, decimals: int | None = None):
    s = QSpinBox() if decimals is None else QDoubleSpinBox()
    if decimals is not None:
        s.setDecimals(decimals)
    s.setRange(low, high)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setValue(value)
    s.setFont(font(13, 500))
    s.setFixedWidth(116)
    s.lineEdit().setTextMargins(9, 0, 0, 0)  # stylesheet padding doesn't reach the text
    s.setKeyboardTracking(False)  # wait until a typed number is finished
    s.valueChanged.connect(on_change)
    return s


class SettingsWindow(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Settings")
        self.resize(760, 600)
        self.setMinimumSize(660, 440)
        self._stack = QStackedWidget()
        self._nav = QVBoxLayout()
        self._nav.setContentsMargins(16, 24, 4, 16)
        self._nav.setSpacing(3)
        self._group = QButtonGroup(self)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        side = QWidget()
        side.setFixedWidth(186)
        side.setLayout(self._nav)
        lay.addWidget(side)
        lay.addWidget(self._stack, 1)
        self._pages = (("General", "settings", self._general), ("Scanner", "scanner", self._scanner),
                       ("Crops", "crop", self._crops), ("Files", "folder", self._files),
                       ("Keyboard", "keyboard", self._keyboard), ("About", "info", self._about))
        for i, (name, icon_name, _build) in enumerate(self._pages):
            b = nav_button(name, icon_name)
            b.setCheckable(True)
            self._group.addButton(b, i)
            self._nav.addWidget(b)
        self._nav.addStretch(1)
        self._group.idClicked.connect(self._stack.setCurrentIndex)
        self.refresh()
        self.show_page(0)
        QShortcut(QKeySequence.Close, self, self.close)

    def refresh(self):
        """Build the pages from the current settings, which may have changed elsewhere: a resumed session brings
        its own."""
        current = max(0, self._stack.currentIndex())
        while self._stack.count():
            page = self._stack.widget(0)
            self._stack.removeWidget(page)
            page.deleteLater()
        for _name, _icon, build in self._pages:
            self._stack.addWidget(build())
        self._stack.setCurrentIndex(current)
        self.restyle()

    def show_page(self, i: int):
        self._group.button(i).setChecked(True)
        self._stack.setCurrentIndex(i)

    def restyle(self):
        recolour_icons(self)
        system.paint_title_bar(self, theme.tokens().bg, theme.tokens().dark)

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        self.setFocus()  # not the first button, which would look picked
        self.restyle()

    # ------------------------------------------------------------------ pages

    def _general(self) -> QWidget:
        s = self.settings
        page = _Page("General")
        look = Segmented(["System", "Light", "Dark"])
        look.setFixedWidth(230)
        look.setCurrentIndex(THEMES.index(s.theme))
        look.currentIndexChanged.connect(lambda i: setattr(s, "theme", THEMES[i]))
        page.add_card(
            _setting("Appearance", "", look),
            _setting("Sounds", "A chime when it's time to swap the photos, or when something needs you.",
                     _toggle(s.sounds, lambda on: setattr(s, "sounds", on))),
            _setting("Show dust", "Pink rings on the scan, around every speck that was filled.",
                     _toggle(s.show_dust, lambda on: setattr(s, "show_dust", on))))
        reset = pill("Reset")
        reset.clicked.connect(self._reset)
        page.add_card(_setting("Reset settings", "Puts everything back to how it came. Your scans aren't touched.",
                               reset))
        return page

    def _scanner(self) -> QWidget:
        s = self.settings
        page = _Page("Scanner")
        region, lay = card()
        grid = QGridLayout()
        lay.addLayout(grid)
        grid.setHorizontalSpacing(10)
        boxes = []

        def region_changed(*_):
            s.update(region=[b.value() for b in boxes])

        for i, (name, low) in enumerate((("From the left", 0), ("From the top", 0), ("Width", 10), ("Height", 10))):
            box = _spin(s.scan.region[i], low, 440, " mm", region_changed, decimals=0)
            box.setAccessibleName(name)
            box.setFixedWidth(104)
            boxes.append(box)
            grid.addWidget(label(name, 13, 500, "field"), 0, i)
            grid.addWidget(box, 1, i)
        area = Segmented(["Everything", "Part of it"])
        area.setFixedWidth(200)
        area.setCurrentIndex(int(s.scan.area_custom))
        area.currentIndexChanged.connect(lambda i: (s.update(area_custom=i == 1), region.setVisible(i == 1)))
        page.add_card(
            _setting("Resolution", "1200 dpi is plenty for a Polaroid. Your scanner has to offer the number you pick, "
                                   "and it's never stretched past what the glass can see.",
                     _spin(s.scan.dpi, 75, 9600, " dpi", lambda v: s.update(dpi=v), step=100)),
            _setting("Glass", "How much of the glass to scan. Less is quicker.", area))
        page.add(region)
        region.setVisible(s.scan.area_custom)
        return page

    def _crops(self) -> QWidget:
        s = self.settings
        page = _Page("Crops")
        page.add_card(
            _setting("Remove dust", "Fills specks and fibres with what's right around them. The untouched crops are "
                                    "kept too.",
                     _toggle(s.scan.dust, lambda on: s.update(dust=on))),
            _setting("Remove scanner lines", "Takes off the thin lines that dust inside a scanner leaves down the "
                                             "whole scan.",
                     _toggle(s.scan.streaks, lambda on: s.update(streaks=on))),
            _setting("Trim the photo", "How far inside the picture's edge to cut, so no frame shows.",
                     _spin(s.scan.inset, 0, 60, " px", lambda v: s.update(inset=v), decimals=0)))
        page.add_card(
            _setting("Ask me below", "When PolaScan is less sure than this about a Polaroid, you get to check it "
                                     "before it's saved.",
                     _spin(round(s.scan.threshold * 100), 0, 100, " %", lambda v: s.update(threshold=v / 100), step=5)),
            _setting("Ask about guessed photos", "Check a scan when the edge of a picture couldn't be seen.",
                     _toggle(s.scan.review_photo, lambda on: s.update(review_photo=on))))
        return page

    def _files(self) -> QWidget:
        s = self.settings
        page = _Page("Files")
        copies = Segmented(["None", "PNG", "JPEG"])
        copies.setFixedWidth(210)
        copies.setCurrentIndex(s.scan.export)
        copies.currentIndexChanged.connect(lambda i: s.update(export=i))
        page.add_card(
            _setting("Extra copies", "Every Polaroid is saved as a lossless TIFF. These go beside them, in exports.",
                     copies),
            _setting("Save detection pictures", "Draws what was found on a copy of each scan. Handy when reporting a "
                                                "problem.",
                     _toggle(s.scan.debug, lambda on: s.update(debug=on))))
        return page

    def _keyboard(self) -> QWidget:
        page = _Page("Keyboard")
        page.add_card(*(row(label(what, 14, 500), label(keys, 14, 600, "soft")) for what, keys in SHORTCUTS))
        return page

    def _about(self) -> QWidget:
        page = _Page("About")
        icon = label()
        icon.setPixmap(_app_icon(64, self.devicePixelRatioF()))
        words = QWidget()
        lay = QVBoxLayout(words)
        lay.setContentsMargins(0, 6, 0, 6)
        lay.setSpacing(2)
        lay.addWidget(label("PolaScan", 20, 660))
        lay.addWidget(label(f"Version {__version__}", 13, 450, "soft"))
        page.add_card(
            row(icon, words, stretch=1, spacing=16),
            label("Scans a handful of Polaroids at once. Everything happens on this computer, and nothing is sent "
                  "anywhere.", 14, 450, wrap=True))
        logs = pill("Open")
        logs.clicked.connect(lambda: system.open_folder(log_folder()))
        details = pill("Copy")
        details.clicked.connect(lambda: self._copy_details(details))
        site = pill("Open")
        site.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(WEBSITE)))
        page.add_card(
            _setting("Website", "nikola.nyc/things/polascan", site),
            _setting("Logs", "What PolaScan was doing, if something went wrong.", logs),
            _setting("Version details", "Paste these into a bug report.", details))
        page.add(label("MIT licence. Set in Allo by Josh Puckett (SIL Open Font License). Made with Qt, OpenCV, NumPy, "
                       "tifffile, imagecodecs and Pillow.", 13, 450, "soft", wrap=True))
        return page

    # ------------------------------------------------------------------ actions

    def _reset(self):
        if QMessageBox.question(self, "Reset settings", "Put every setting back to how it came?") == QMessageBox.Yes:
            self.settings.reset()
            self.refresh()

    def _copy_details(self, button):
        import cv2
        import PySide6
        QGuiApplication.clipboard().setText(
            f"PolaScan {__version__}\n{platform.platform()}\nPython {platform.python_version()}, "
            f"Qt {PySide6.__version__}, OpenCV {cv2.__version__}")
        button.setText("Copied")


def _app_icon(size: int, dpr: float) -> QPixmap:
    pm = QPixmap(str(theme.ASSETS / "polascan.png")).scaledToWidth(round(size * dpr), Qt.SmoothTransformation)
    pm.setDevicePixelRatio(dpr)
    return pm
