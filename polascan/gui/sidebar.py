"""The sidebar: what you can do, the session's running total, and the scans from this run."""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from ..pipeline import ScanResult
from ..session import Session
from . import theme
from .dots import DotLabel
from .widgets import HistoryRow, heading, icon_button, label, nav_button


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


@dataclass(eq=False)
class HistoryEntry:
    """A scan from this run that you can click back to."""
    scan_no: int
    result: ScanResult
    thumbs: list
    numbers: dict[int, int]  # detection index -> Polaroid number
    flagged: bool = False
    row: HistoryRow | None = field(default=None, repr=False)

    @property
    def title(self) -> str:
        return f"Scan {self.scan_no:03d}"


class Sidebar(QWidget):
    entry_clicked = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(252)
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 20, 10, 14)
        v.setSpacing(2)

        brand = QHBoxLayout()
        brand.setContentsMargins(6, 0, 0, 0)
        brand.setSpacing(10)
        icon = QPixmap(str(theme.ASSETS / "polascan.png")).scaledToWidth(64, Qt.SmoothTransformation)
        icon.setDevicePixelRatio(2)
        picture = label()
        picture.setPixmap(icon)
        brand.addWidget(picture)
        brand.addWidget(label("PolaScan", 21, 660), 1)
        v.addLayout(brand)
        v.addSpacing(22)

        self.new = nav_button("New session", "plus")
        self.arrange = nav_button("Arrange and export", "layers")
        self.arrange.setToolTip("Put the saved Polaroids in the order things happened, and make copies to share")
        self.open = nav_button("Open folder", "folder")
        self.finish = nav_button("Finish session", "check")
        for b in (self.new, self.arrange, self.open, self.finish):
            v.addWidget(b)
        v.addSpacing(26)

        about = QVBoxLayout()
        about.setContentsMargins(12, 0, 8, 0)
        about.setSpacing(4)
        self.name = label("", 16, 640, wrap=True)
        self.total = DotLabel(pitch=6)
        self.info = label("", 13, 450, "soft", wrap=True)
        about.addWidget(self.name)
        about.addSpacing(8)
        about.addWidget(self.total)
        about.addSpacing(6)
        about.addWidget(self.info)
        v.addLayout(about)
        v.addSpacing(26)

        self.run_title = heading("This run")
        self.run_title.setContentsMargins(12, 0, 0, 4)
        self.run_title.hide()
        v.addWidget(self.run_title)
        rows = QWidget()
        self._rows = QVBoxLayout(rows)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(2)
        self._rows.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFocusPolicy(Qt.NoFocus)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(rows)
        v.addWidget(scroll, 1)

        bottom = QHBoxLayout()
        self.settings = nav_button("Settings", "settings")
        self.theme = icon_button("moon", "Dark or light")
        bottom.addWidget(self.settings, 1)
        bottom.addWidget(self.theme)
        v.addLayout(bottom)

    def show_session(self, session: Session | None, writing: int = 0):
        """`writing` is how many raw scans are still on their way to the disk."""
        self.total.setVisible(session is not None)
        if session is None:
            self.name.setText("No session yet")
            self.name.setToolTip("")
            self.info.setText("Everything you scan goes into a folder you pick.")
            return
        saved, scans = (session.state.totals.get(k, 0) for k in ("saved", "scans"))
        self.name.setText(session.root.name or str(session.root))
        self.name.setToolTip(str(session.root))
        self.total.setText(str(saved))
        lines = [f"Polaroid{'' if saved == 1 else 's'} from {plural(scans, 'scan')}"]
        if 0 < session.stats.saved < saved:
            lines.append(f"{session.stats.saved:,} of them this run")
        if writing:
            lines.append(f"Writing {plural(writing, 'raw scan')}…")
        self.info.setText("\n".join(lines))

    def show_history(self, entries: list[HistoryEntry], active: HistoryEntry | None):
        while self._rows.count() > 1:
            w = self._rows.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        for i, e in enumerate(entries):
            e.row = HistoryRow(e.title, len(e.numbers), theme.WARN if e.flagged else theme.OK)
            e.row.setToolTip("Something in this scan was flagged" if e.flagged else "")
            e.row.clicked.connect(lambda _=False, e=e: self.entry_clicked.emit(e))
            self._rows.insertWidget(i, e.row)
        self.run_title.setVisible(bool(entries))
        self.mark(entries, active)

    @staticmethod
    def mark(entries: list[HistoryEntry], active: HistoryEntry | None):
        for e in entries:
            if e.row is not None:
                e.row.active = e is active
                e.row.update()
