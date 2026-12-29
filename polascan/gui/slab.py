"""The action slab: the big block of colour that says what to do next and holds the one button that does it."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from . import system, theme
from .dots import DotLabel
from .theme import DUR_SLOW, Flood, font, rgba
from .widgets import animation, label


class DotProgress(QWidget):
    """Progress as a row of dots that fill up. Without a known end, a light runs along them instead."""

    PITCH = 9

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ink = QColor(theme.PAPER)
        self._fraction: float | None = None
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self.setFixedHeight(self.PITCH)

    def set_ink(self, ink: str):
        self._ink = QColor(ink)
        self.update()

    def set_fraction(self, fraction: float | None):
        self._fraction = fraction
        self.update()

    def showEvent(self, _event):  # noqa: N802
        if system.animations_enabled():
            self._timer.start()

    def hideEvent(self, _event):  # noqa: N802
        self._timer.stop()

    def _tick(self):
        if self._fraction is None:
            self._phase = (self._phase + 0.018) % 1.0
            self.update()

    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        n = max(1, self.width() // self.PITCH)
        for i in range(n):
            if self._fraction is None:
                lit = max(0.0, 1 - abs(i - (self._phase * (n + 8) - 4)) / 4)
            else:
                lit = max(0.0, min(1.0, self._fraction * n - i))
            p.setBrush(theme.alpha(self._ink, 0.28 + 0.72 * lit))
            p.drawEllipse(QPointF((i + 0.5) * self.PITCH, self.PITCH / 2), 3, 3)


class KeyCap(QWidget):
    """The key that does the same as the button beside it. Painted, because a see-through border from a
    stylesheet overlaps itself at the corners."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._text, self._ink = "", QColor(theme.PAPER)
        self.setFont(font(12, 600))

    def set_text(self, text: str):
        self._text = text
        self.setFixedSize(self.fontMetrics().horizontalAdvance(text) + 18, 24)
        self.update()

    def set_ink(self, ink: str):
        self._ink = QColor(ink)
        self.update()

    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(theme.alpha(self._ink, 0.4), 1.5))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 7, 7)
        p.setPen(self._ink)
        p.drawText(self.rect(), Qt.AlignCenter, self._text)


class Slab(QWidget):
    """Buttons are added once with `add` and picked per state with `show_actions`."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._flood = theme.STATE_FLOOD["ready"]
        self._fill = QColor(self._flood.fill)
        self._from = QColor(self._fill)
        self._anim = animation(self, self._blend, DUR_SLOW)
        self._buttons: dict[str, QPushButton] = {}
        self._keys: dict[str, str] = {}
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(200)

        self.figure = DotLabel(pitch=5)
        self.title = label("", 23, 640, wrap=True)
        self.caption = label("", 14, 500, wrap=True)
        self.progress = DotProgress()
        self._key = KeyCap()
        self._left, self._right = QHBoxLayout(), QHBoxLayout()
        self._left.setSpacing(6)
        self._right.setSpacing(10)
        self._right.addWidget(self._key, 0, Qt.AlignVCenter)

        bottom = QHBoxLayout()
        bottom.addLayout(self._left)
        bottom.addStretch(1)
        bottom.addLayout(self._right)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 22, 18, 18)
        lay.setSpacing(8)
        lay.addWidget(self.figure)
        lay.addSpacing(4)
        lay.addWidget(self.title)
        lay.addWidget(self.caption)
        lay.addSpacing(4)
        lay.addWidget(self.progress)
        lay.addStretch(1)
        lay.addSpacing(8)
        lay.addLayout(bottom)
        self.progress.hide()
        self._restyle()

    # ------------------------------------------------------------------ actions

    def add(self, name: str, text: str, on_click, primary=False, key: str = "") -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("primary" if primary else "secondary")
        b.setFont(font(16, 640) if primary else font(13, 600))
        b.setCursor(Qt.PointingHandCursor)
        b.setFocusPolicy(Qt.TabFocus)
        b.clicked.connect(lambda: on_click())
        b.hide()
        (self._right if primary else self._left).addWidget(b, 0, Qt.AlignVCenter)
        self._buttons[name] = b
        self._keys[name] = key
        return b

    def __getitem__(self, name: str) -> QPushButton:
        return self._buttons[name]

    def show_actions(self, *names: str):
        """Show these buttons and hide the rest. The first one's key is shown beside it."""
        for name, b in self._buttons.items():
            b.setVisible(name in names)
        key = self._keys[names[0]] if names else ""
        self._key.set_text(key)
        self._key.setVisible(bool(key))

    # ------------------------------------------------------------------ words

    def say(self, title: str, caption: str = "", figure: str = ""):
        self.title.setText(title)
        self.set_caption(caption)
        self.set_figure(figure)

    def set_caption(self, text: str):
        self.caption.setText(text)
        self.caption.setVisible(bool(text))

    def set_figure(self, text: str):
        """A number in dots above the words, or "" for none."""
        self.figure.setText(text)
        self.figure.setVisible(bool(text))

    # ------------------------------------------------------------------ colour

    def set_flood(self, flood: Flood):
        if flood == self._flood:
            return
        self._from, self._flood = QColor(self._fill), flood
        self._anim.stop()
        if self.isVisible():
            self._anim.setStartValue(0.0)
            self._anim.setEndValue(1.0)
            self._anim.start()
        else:
            self._blend(1.0)
        self._restyle()

    def _blend(self, v):
        self._fill = theme.mix(self._from, self._flood.fill, float(v))
        self.update()

    def _restyle(self):
        ink = self._flood.ink
        paper = self._flood.fill if ink == theme.PAPER else theme.PAPER
        self.figure.set_colour(ink)
        self.progress.set_ink(ink)
        self._key.set_ink(ink)
        self.setStyleSheet(f"""
            QLabel {{ color: {ink}; background: transparent; }}
            QPushButton#primary {{ background: {ink}; color: {paper}; border: 2px solid {ink};
                border-radius: 23px; padding: 0 24px; min-height: 42px; }}
            QPushButton#primary:hover {{ background: {rgba(ink, 0.88)}; border-color: transparent; }}
            QPushButton#primary:pressed {{ background: {rgba(ink, 0.78)}; }}
            QPushButton#primary:focus, QPushButton#secondary:focus {{ border: 2px solid
                {theme.BLUE if ink == theme.INK else theme.INK}; }}
            QPushButton#primary:disabled {{ background: {rgba(ink, 0.4)}; border-color: transparent; }}
            QPushButton#secondary {{ background: {rgba(ink, 0.13)}; color: {ink}; border: 2px solid transparent;
                border-radius: 17px; padding: 0 12px; min-height: 30px; }}
            QPushButton#secondary:hover {{ background: {rgba(ink, 0.22)}; }}
            QPushButton#secondary:disabled {{ color: {rgba(ink, 0.5)}; }}
        """)

    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(self._fill)
        p.drawRoundedRect(QRectF(self.rect()), theme.RADIUS_CARD, theme.RADIUS_CARD)
