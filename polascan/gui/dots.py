"""The dot matrix: numbers, the empty canvas and the scanning light are all drawn from one grid of dots.

The numbers are omuo speck's (https://github.com/xcproj/omuo-speck), copied dot for dot from its glyphs.txt. They
are drawn here rather than set in the font, so they stay crisp at any size.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

ROWS = 7

# omuo speck's own drawings: seven rows each, and "#" is a dot. If the font's numbers change, change these too.
GLYPHS = {
    "0": (" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "),
    "1": ("  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "),
    "2": (" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"),
    "3": (" ### ", "#   #", "    #", "  ## ", "    #", "#   #", " ### "),
    "4": ("   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "),
    "5": ("#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "),
    "6": (" ### ", "#    ", "#    ", "#### ", "#   #", "#   #", " ### "),
    "7": ("#####", "    #", "   # ", "  #  ", "  #  ", "  #  ", "  #  "),
    "8": (" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "),
    "9": (" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "),
    ":": (" ", " ", "#", " ", " ", "#", " "),
    "/": ("    #", "    #", "   # ", "  #  ", " #   ", "#    ", "#    "),
    "-": ("   ", "   ", "   ", "###", "   ", "   ", "   "),
    " ": ("  ",) * ROWS,
}


def columns(text: str) -> int:
    """How many dots wide `text` is, with one empty column between glyphs."""
    return sum(len(GLYPHS[c][0]) + 1 for c in text) - 1 if text else 0


def draw_text(p: QPainter, text: str, x: float, y: float, pitch: float, colour: QColor):
    """Draw `text` with its top-left dot cell at (x, y). `pitch` is the distance between dots."""
    p.setPen(Qt.NoPen)
    p.setBrush(colour)
    r = pitch * 0.47
    for c in text:
        glyph = GLYPHS[c]
        for row, line in enumerate(glyph):
            for col, dot in enumerate(line):
                if dot == "#":
                    p.drawEllipse(QPointF(x + (col + 0.5) * pitch, y + (row + 0.5) * pitch), r, r)
        x += (len(glyph[0]) + 1) * pitch


class DotLabel(QWidget):
    """A number set in dots, e.g. a count or a running clock."""

    def __init__(self, text: str = "", pitch: float = 4, colour: str | None = None, parent=None):
        super().__init__(parent)
        self._text, self._pitch, self._colour = "", pitch, colour
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setText(text)

    def text(self) -> str:
        return self._text

    def setText(self, text: str):  # noqa: N802 - mirrors QLabel
        if text == self._text and self.accessibleName():
            return
        self._text = text
        self.setAccessibleName(text)
        self.updateGeometry()
        self.update()

    def set_colour(self, colour: str | None):
        """None follows the theme's text colour."""
        self._colour = colour
        self.update()

    def sizeHint(self):  # noqa: N802
        return QSize(math.ceil(columns(self._text) * self._pitch), math.ceil(ROWS * self._pitch))

    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        colour = QColor(self._colour) if self._colour else self.palette().windowText().color()
        draw_text(p, self._text, 0, 0, self._pitch, colour)


def grid_tile(pitch: int, colour: QColor, dpr: float) -> QPixmap:
    """One cell of the background grid, ready for QPainter.drawTiledPixmap."""
    size = round(pitch * dpr)
    pm = QPixmap(size, size)
    pm.setDevicePixelRatio(size / pitch)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(colour)
    p.drawEllipse(QPointF(pitch / 2, pitch / 2), 1.1, 1.1)
    p.end()
    return pm


# PolaScan's mark on the grid: a print with a thick bottom border and a round picture.
MARK_COLS, MARK_ROWS = 13, 16
_PICTURE = range(1, 12)  # rows and columns the picture covers
_CENTRE, _RADIUS = 6, 3.7


def draw_mark(p: QPainter, centre: QPointF, pitch: float, frame: QColor, picture: QColor, circle: QColor,
              light: float | None = None):
    """Draw the mark in dots. `light` is the scanning light's position, 0 at the top and 1 at the bottom:
    the dots under it glow and the rest wait dimly."""
    left = centre.x() - MARK_COLS * pitch / 2
    top = centre.y() - MARK_ROWS * pitch / 2
    p.setPen(Qt.NoPen)
    for row in range(MARK_ROWS):
        glow = 1.0
        if light is not None:
            behind = light * (MARK_ROWS + 8) - 2 - row  # rows since the light passed this one
            glow = 0.22 + 0.78 * (max(0.0, 1 - behind / 7) if behind >= 0 else max(0.0, 1 + behind / 1.5))
        for col in range(MARK_COLS):
            in_picture = row in _PICTURE and col in _PICTURE
            in_circle = math.hypot(col - _CENTRE, row - _CENTRE) <= _RADIUS
            colour = QColor(circle if in_circle else picture if in_picture else frame)
            colour.setAlphaF(colour.alphaF() * glow)
            p.setBrush(colour)
            r = pitch * (0.44 if in_circle or not in_picture else 0.2)
            p.drawEllipse(QPointF(left + (col + 0.5) * pitch, top + (row + 0.5) * pitch), r, r)
