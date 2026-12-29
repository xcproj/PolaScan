"""The look, shared with the omuo apps and niko.computer: Allo in plain sentences, numbers in dots, near-black
canvases, fully round controls, and one vivid colour that says what state the app is in."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

ASSETS = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])) / "assets"

INK = "#131313"
PAPER = "#FFFFFF"
BLUE = "#0A6FEB"
GREEN = "#2BD48F"
AMBER = "#FFB514"
RED = "#E0301A"
VIOLET = "#7A2CFF"


class Flood(NamedTuple):
    """What the action slab is filled with, and the ink that reads on it (all at least 4.5:1)."""
    fill: str
    ink: str


STATE_FLOOD = {
    "nosession": Flood(BLUE, PAPER), "ready": Flood(BLUE, PAPER), "busy": Flood(BLUE, PAPER),
    "review": Flood(AMBER, INK), "waitswap": Flood(GREEN, INK), "error": Flood(RED, PAPER),
    "finished": Flood(VIOLET, PAPER),
}

# marks on the scan
OK = QColor(GREEN)
WARN = QColor(AMBER)
SKIP = QColor("#8A8A90")
EDITED = QColor("#4C9BFF")
PHOTO = QColor("#8CC8FF")
DUST = QColor("#FF5FA2")

RADIUS_CARD = 20
RADIUS_TILE = 14
RADIUS_FIELD = 10
DUR_FAST, DUR, DUR_SLOW = 160, 240, 380  # ms


@dataclass(frozen=True)
class Tokens:
    dark: bool
    bg: str
    card: str
    field: str
    text: str
    soft: str  # secondary text and icons
    hover: str
    line: str
    work: str  # the canvas; dark in both themes because scans read best on it


LIGHT = Tokens(False, bg="#FDFDFC", card="#F3F3F1", field="#FFFFFF", text=INK, soft="#6B6B70", hover="#ECEBE7",
               line="#E2E2E0", work="#0D0F11")
DARK = Tokens(True, bg="#0D0F11", card="#17191D", field="#24272C", text="#F5F5F3", soft="#9A9AA0",
              hover="#1F2226", line="#2A2D32", work="#17191D")

_current = LIGHT


def tokens() -> Tokens:
    return _current


def set_dark(dark: bool) -> Tokens:
    global _current
    _current = DARK if dark else LIGHT
    return _current


# ---------------------------------------------------------------------------------------------- type

_family = "Segoe UI"


def load_fonts():
    """Register the bundled Allo. Without it the system font is used."""
    global _family
    fid = QFontDatabase.addApplicationFont(str(ASSETS / "fonts" / "Allo.ttf"))
    families = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
    if families:
        _family = families[0]


def font(px: float, weight: int = 450) -> QFont:
    """Allo with slightly rounded ends, set tighter as it gets larger or heavier."""
    f = QFont(_family)
    f.setPixelSize(round(px))
    f.setWeight(QFont.Weight(weight))
    f.setVariableAxis(QFont.Tag.fromString("ROND"), 50)
    f.setLetterSpacing(QFont.PercentageSpacing, 97 if px >= 20 else 98.5 if weight >= 600 else 99.5)
    f.setHintingPreference(QFont.PreferNoHinting)
    return f


# ---------------------------------------------------------------------------------------------- icons


@lru_cache(maxsize=256)
def _svg(name: str, colour: str) -> QByteArray:
    raw = (ASSETS / "icons" / f"{name}.svg").read_text(encoding="utf-8")
    return QByteArray(raw.replace("currentColor", colour).encode())


@lru_cache(maxsize=256)
def _pixmap(name: str, colour: str, size: int, dpr: float) -> QPixmap:
    pm = QPixmap(QSize(round(size * dpr), round(size * dpr)))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    QSvgRenderer(_svg(name, colour)).render(p, QRectF(pm.rect()))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def pixmap(name: str, colour: str, size: int, dpr: float = 3.0) -> QPixmap:
    return _pixmap(name, QColor(colour).name(), size, dpr)


def icon(name: str, colour: str, size: int = 18) -> QIcon:
    return QIcon(pixmap(name, colour, size))


def icon_file(name: str, colour: str, folder: Path) -> str:
    """A recoloured copy on disk, because stylesheets can only load arrows from a url()."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}-{QColor(colour).name()[1:]}.svg"
    path.write_bytes(bytes(_svg(name, QColor(colour).name())))
    return path.as_posix()


# ---------------------------------------------------------------------------------------------- colour


def mix(a: str | QColor, b: str | QColor, t: float) -> QColor:
    a, b = QColor(a), QColor(b)
    return QColor(*(round(x + (y - x) * t) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3])))


def alpha(c: str | QColor, a: float) -> QColor:
    c = QColor(c)
    c.setAlphaF(a)
    return c


def rgba(c: str | QColor, a: float) -> str:
    c = QColor(c)
    return f"rgba({c.red()},{c.green()},{c.blue()},{a:.3f})"


def ink_on(c: str | QColor) -> str:
    """Black or white, whichever reads better on `c`."""
    def channel(v: float) -> float:
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    c = QColor(c)
    luminance = 0.2126 * channel(c.redF()) + 0.7152 * channel(c.greenF()) + 0.0722 * channel(c.blueF())
    return INK if luminance > 0.19 else PAPER


# ---------------------------------------------------------------------------------------------- Qt styling


def palette(t: Tokens) -> QPalette:
    pal = QPalette()
    for role, colour in (
            (QPalette.Window, t.bg), (QPalette.Base, t.field), (QPalette.AlternateBase, t.card),
            (QPalette.Text, t.text), (QPalette.WindowText, t.text), (QPalette.Button, t.card),
            (QPalette.ButtonText, t.text), (QPalette.Highlight, BLUE), (QPalette.HighlightedText, PAPER),
            (QPalette.ToolTipBase, t.card), (QPalette.ToolTipText, t.text), (QPalette.PlaceholderText, t.soft)):
        pal.setColor(role, QColor(colour))
    return pal


def stylesheet(t: Tokens, icon_folder: Path) -> str:
    down = icon_file("chevron-down", t.soft, icon_folder)
    up = icon_file("chevron-up", t.soft, icon_folder)
    fields = "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox"
    return f"""
* {{ outline: none; }}
QMainWindow, QDialog, QMessageBox, QWidget#page {{ background: {t.bg}; }}
QWidget {{ color: {t.text}; }}
QToolTip {{ background: {t.card}; color: {t.text}; border: 1px solid {t.line}; padding: 6px 9px; }}

QLabel#soft, QLabel#field {{ color: {t.soft}; }}
QLabel:disabled {{ color: {t.soft}; }}
QLabel#warn {{ color: {'#FFC94D' if t.dark else '#8F5E00'}; }}
QFrame#card {{ background: {t.card}; border-radius: {RADIUS_CARD}px; }}
QFrame#line {{ background: {t.line}; border: none; }}

{fields} {{ background: {t.field}; border: 1.5px solid transparent; border-radius: {RADIUS_FIELD}px;
    padding: 0 10px; min-height: 31px; selection-background-color: {BLUE}; selection-color: {PAPER}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {BLUE}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {t.soft}; }}
QWidget#onPage QLineEdit, QWidget#onPage QComboBox, QWidget#onPage QSpinBox, QWidget#onPage QDoubleSpinBox {{
    background: {t.card}; }}
QComboBox::drop-down {{ border: none; width: 28px; }}
QComboBox::down-arrow {{ image: url("{down}"); width: 14px; height: 14px; }}
QComboBox QAbstractItemView {{ background: {t.card}; border: 1px solid {t.line}; padding: 4px;
    selection-background-color: {t.hover}; selection-color: {t.text}; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none; width: 22px; background: transparent; }}
QAbstractSpinBox::up-arrow {{ image: url("{up}"); width: 11px; height: 11px; }}
QAbstractSpinBox::down-arrow {{ image: url("{down}"); width: 11px; height: 11px; }}

QPushButton#pill, QMessageBox QPushButton {{ background: {t.card}; border: 1.5px solid transparent;
    border-radius: 16px; padding: 0 14px; min-height: 29px; }}
QMessageBox QPushButton {{ min-width: 64px; }}
QPushButton#pill:hover, QMessageBox QPushButton:hover {{ background: {t.hover}; }}
QPushButton#pill:pressed {{ background: {t.line}; }}
QPushButton#pill:checked {{ background: {t.text}; color: {t.bg}; }}
QPushButton#pill:focus, QMessageBox QPushButton:focus {{ border-color: {BLUE}; }}
QPushButton#pill:disabled {{ color: {t.soft}; }}
QFrame#card QPushButton#pill {{ background: {t.field}; }}
QFrame#card QPushButton#pill:hover {{ background: {t.hover}; }}
QPushButton#strong {{ background: {t.text}; color: {t.bg}; border: 1.5px solid transparent; border-radius: 20px;
    padding: 0 18px; min-height: 37px; }}
QPushButton#strong:hover {{ background: {mix(t.text, t.bg, 0.16).name()}; }}
QPushButton#strong:focus {{ border-color: {BLUE}; }}
QPushButton#strong:disabled {{ background: {t.hover}; color: {t.soft}; }}
QPushButton#icon {{ background: transparent; border: 1.5px solid transparent; border-radius: 16px; }}
QPushButton#icon:hover {{ background: {t.hover}; }}
QPushButton#icon:focus {{ border-color: {BLUE}; }}
QPushButton#nav {{ background: transparent; border: 1.5px solid transparent; border-radius: 17px; text-align: left;
    padding: 0 11px; min-height: 31px; }}
QPushButton#nav:hover {{ background: {t.hover}; }}
QPushButton#nav:checked {{ background: {t.card}; }}
QPushButton#nav:focus {{ border-color: {BLUE}; }}
QPushButton#nav:disabled {{ color: {t.soft}; }}

QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {rgba(t.soft, 0.35)}; border-radius: 3px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {rgba(t.soft, 0.6)}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; border: none; width: 0; height: 0; }}
QTextEdit {{ background: {t.card}; border: none; border-radius: {RADIUS_FIELD}px; padding: 8px; }}
"""
