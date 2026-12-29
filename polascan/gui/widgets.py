"""Controls shared by every window: switch, segmented control, stepper, buttons, labels and picture previews."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QPointF, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractButton, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from . import system, theme
from .theme import DUR, DUR_FAST, font


def animation(parent, on_value, duration=DUR) -> QVariantAnimation:
    a = QVariantAnimation(parent)
    a.setDuration(duration if system.animations_enabled() else 0)
    a.setEasingCurve(QEasingCurve.OutQuint)
    a.valueChanged.connect(on_value)
    return a


def _focus_ring(p: QPainter, r: QRectF, radius: float):
    p.setPen(QPen(QColor(theme.BLUE), 1.5))
    p.setBrush(Qt.NoBrush)
    p.drawRoundedRect(r.adjusted(0.75, 0.75, -0.75, -0.75), radius, radius)


# ---------------------------------------------------------------------------------------------- switch


class Toggle(QAbstractButton):
    W, H = 40, 24

    def __init__(self, name: str = "", parent=None):
        super().__init__(parent)
        self.setAccessibleName(name)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._pos = 0.0
        self._anim = animation(self, self._move, DUR_FAST)
        self.toggled.connect(self._slide)

    def sizeHint(self):  # noqa: N802
        return QSize(self.W, self.H)

    def _move(self, v):
        self._pos = float(v)
        self.update()

    def _slide(self, on):
        self._anim.stop()
        if not self.isVisible():
            self._move(on)
            return
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def paintEvent(self, _event):  # noqa: N802
        t = theme.tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 0, self.W, self.H)
        p.setOpacity(1.0 if self.isEnabled() else 0.45)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.mix(theme.mix(t.soft, t.bg, 0.45), theme.BLUE, self._pos))
        p.drawRoundedRect(r, self.H / 2, self.H / 2)
        p.setBrush(QColor(theme.PAPER))
        knob = self.H - 6
        p.drawEllipse(QRectF(3 + self._pos * (self.W - self.H), 3, knob, knob))
        if self.hasFocus():
            _focus_ring(p, r, self.H / 2)


# ---------------------------------------------------------------------------------------------- segmented


class Segmented(QWidget):
    """A few options on one round track. The chosen one sits on a pill that slides between them."""

    currentIndexChanged = Signal(int)

    def __init__(self, options: list[str], name: str = "", parent=None, on_page=False):
        super().__init__(parent)
        self.setAccessibleName(name)
        self.options = list(options)
        self.on_page = on_page
        self._index = 0
        self._pill = 0.0  # where the pill is, in segments
        self._hover = -1
        self._anim = animation(self, self._move)
        self._font = font(13, 600)
        self.setFixedHeight(34)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.TabFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self):  # noqa: N802
        widest = max(QFontMetricsF(self._font).horizontalAdvance(o) for o in self.options)
        return QSize(round((widest + 26) * len(self.options) + 6), self.height())

    minimumSizeHint = sizeHint

    def currentIndex(self) -> int:  # noqa: N802 - mirrors QComboBox
        return self._index

    def setCurrentIndex(self, i: int, animate=False):  # noqa: N802
        i = max(0, min(len(self.options) - 1, int(i)))
        changed, self._index = i != self._index, i
        self._anim.stop()
        if animate and changed:
            self._anim.setStartValue(self._pill)
            self._anim.setEndValue(float(i))
            self._anim.start()
        else:
            self._move(i)
        if changed:
            self.currentIndexChanged.emit(i)

    def _move(self, v):
        self._pill = float(v)
        self.update()

    def _segment(self, i: float) -> QRectF:
        w = (self.width() - 6) / len(self.options)
        return QRectF(3 + i * w, 3, w, self.height() - 6)

    def _at(self, x: float) -> int:
        return max(0, min(len(self.options) - 1, int((x - 3) // self._segment(0).width())))

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.LeftButton:
            self.setCurrentIndex(self._at(e.position().x()), animate=True)

    def mouseMoveEvent(self, e):  # noqa: N802
        self._hover = self._at(e.position().x())
        self.update()

    def leaveEvent(self, _event):  # noqa: N802
        self._hover = -1
        self.update()

    def event(self, e):
        if e.type() == QEvent.ShortcutOverride and e.key() in (Qt.Key_Left, Qt.Key_Right):
            e.accept()  # the window uses the arrows too, but here they move the pill
            return True
        return super().event(e)

    def keyPressEvent(self, e):  # noqa: N802
        step = {Qt.Key_Left: -1, Qt.Key_Right: 1}.get(e.key())
        if step is None:
            super().keyPressEvent(e)
        else:
            self.setCurrentIndex(self._index + step, animate=True)

    def paintEvent(self, _event):  # noqa: N802
        t = theme.tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(1.0 if self.isEnabled() else 0.45)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t.card if self.on_page else t.field))
        p.drawRoundedRect(QRectF(self.rect()), self.height() / 2, self.height() / 2)
        pill = self._segment(self._pill)
        p.setBrush(QColor(t.text))
        p.drawRoundedRect(pill, pill.height() / 2, pill.height() / 2)
        p.setFont(self._font)
        for i, option in enumerate(self.options):
            rest = t.text if i == self._hover else t.soft
            p.setPen(theme.mix(rest, t.bg, max(0.0, 1 - abs(self._pill - i))))
            p.drawText(self._segment(i), Qt.AlignCenter, option)
        if self.hasFocus():
            _focus_ring(p, QRectF(self.rect()), self.height() / 2)


# ---------------------------------------------------------------------------------------------- stepper


class Stepper(QWidget):
    """[ - ]  value  [ + ], with a word for the lowest value (e.g. "Auto")."""

    valueChanged = Signal(int)

    def __init__(self, low: int, high: int, lowest_word: str = "", name: str = "", parent=None):
        super().__init__(parent)
        self._low, self._high, self._value, self._word = low, high, low, lowest_word
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._minus, self._plus = pill("−"), pill("+")
        for button, step, verb in ((self._minus, -1, "Fewer"), (self._plus, 1, "More")):
            button.setFixedSize(34, 32)
            button.setStyleSheet("padding: 0")
            button.setAutoRepeat(True)
            button.setAccessibleName(f"{verb}: {name}")
            button.clicked.connect(lambda _=False, s=step: self.setValue(self._value + s))
        self._label = label("", 14, 600)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setFixedWidth(52)
        for w in (self._minus, self._label, self._plus):
            lay.addWidget(w)
        lay.addStretch(1)
        self._render()

    def value(self) -> int:
        return self._value

    def setValue(self, v: int):  # noqa: N802
        v = max(self._low, min(self._high, int(v)))
        changed, self._value = v != self._value, v
        self._render()
        if changed:
            self.valueChanged.emit(v)

    def _render(self):
        lowest = self._value == self._low
        self._label.setText(self._word if lowest and self._word else str(self._value))
        self._minus.setEnabled(not lowest)
        self._plus.setEnabled(self._value < self._high)


# ---------------------------------------------------------------------------------------------- buttons


def _button(text: str, kind: str, icon_name: str | None, icon_px: int) -> QPushButton:
    b = QPushButton(text.replace("&", "&&"))  # a lone & would underline the next letter
    b.setObjectName(kind)
    b.setFont(font(14, 560))
    b.setCursor(Qt.PointingHandCursor)
    b.setFocusPolicy(Qt.TabFocus)  # not on click, so Space keeps working after using the mouse
    if icon_name:
        b.setProperty("icon_name", icon_name)
        b.setIconSize(QSize(icon_px, icon_px))
        b.setIcon(theme.icon(icon_name, theme.tokens().text, icon_px))
    return b


def pill(text: str, icon_name: str | None = None, checkable=False) -> QPushButton:
    b = _button(text, "pill", icon_name, 16)
    b.setFont(font(13, 600))
    b.setCheckable(checkable)
    return b


def strong_button(text: str, icon_name: str | None = None) -> QPushButton:
    b = _button(text, "strong", icon_name, 18)
    b.setFont(font(14, 620))
    return b


def icon_button(icon_name: str, tip: str) -> QPushButton:
    b = _button("", "icon", icon_name, 19)
    b.setFixedSize(34, 34)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    return b


def nav_button(text: str, icon_name: str) -> QPushButton:
    return _button("  " + text, "nav", icon_name, 19)


def recolour_icons(root: QWidget):
    """Draw every button's icon again in the current theme's colours."""
    t = theme.tokens()
    for b in root.findChildren(QAbstractButton):
        name = b.property("icon_name")
        if name:
            colour = {"icon": t.soft, "strong": t.bg}.get(b.objectName(), t.text)
            b.setIcon(theme.icon(name, colour, b.iconSize().width()))


# ---------------------------------------------------------------------------------------------- text and layout


def label(text: str = "", px: float = 13, weight: int = 450, name: str = "", wrap=False) -> QLabel:
    lab = QLabel(text)
    lab.setTextFormat(Qt.PlainText)
    lab.setFont(font(px, weight))
    lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def heading(text: str) -> QLabel:
    return label(text, 13, 600, "soft")


def row(*widgets: QWidget, stretch: int = 0, spacing: int = 6) -> QWidget:
    """Widgets side by side; `stretch` is the index of the one that takes the spare room."""
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for i, w in enumerate(widgets):
        lay.addWidget(w, 1 if i == stretch else 0)
    return box


def form_row(text: str, widget: QWidget) -> QWidget:
    lab = label(text, 13, 500, "field")
    lab.setFixedWidth(88)
    return row(lab, widget, stretch=1, spacing=10)


def card(spacing: int = 12) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(spacing)
    return frame, lay


def draw_fitted(p: QPainter, pm: QPixmap, box: QRectF, max_scale: float = 8.0):
    """Draw `pm` as large as fits in the middle of `box`."""
    s = min(box.width() / pm.width(), box.height() / pm.height(), max_scale)
    w, h = pm.width() * s, pm.height() * s
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    p.drawPixmap(QRectF(box.center().x() - w / 2, box.center().y() - h / 2, w, h), pm, QRectF(pm.rect()))


class PicturePreview(QWidget):
    """One Polaroid, as large as fits, on the dark canvas."""

    def __init__(self, empty_text: str, parent=None):
        super().__init__(parent)
        self.empty_text = empty_text
        self._pm: QPixmap | None = None
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_pixmap(self, pm: QPixmap | None):
        self._pm = pm
        self.update()

    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(r, theme.RADIUS_CARD, theme.RADIUS_CARD)
        p.fillPath(path, QColor(theme.tokens().work))
        if self._pm is None or self._pm.isNull():
            p.setPen(QColor(theme.SKIP))
            p.setFont(font(13, 500))
            p.drawText(r, Qt.AlignCenter, self.empty_text)
        else:
            draw_fitted(p, self._pm, r.adjusted(18, 18, -18, -18), 2.0)


# ---------------------------------------------------------------------------------------------- tiles and rows


def draw_badge(p: QPainter, centre: QPointF, radius: float, text: str, fill: QColor):
    p.setPen(Qt.NoPen)
    p.setBrush(fill)
    p.drawEllipse(centre, radius, radius)
    p.setPen(QColor(theme.ink_on(fill)))
    p.setFont(font(radius * 0.98, 700))
    p.drawText(QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius), Qt.AlignCenter, text)


class CropTile(QWidget):
    """One Polaroid of the current scan, with its number in the status colour. While reviewing it also has a
    check in the corner to keep or skip it."""

    clicked = Signal(int)
    keepToggled = Signal(int, bool)

    W, H = 114, 144

    def __init__(self, index: int, pm: QPixmap | None, caption: str, status: QColor, keep=True, reviewing=False,
                 parent=None):
        super().__init__(parent)
        self.index, self.pm, self.caption, self.status = index, pm, caption, QColor(status)
        self.keep, self.reviewing = keep, reviewing
        self.selected = False
        self._hover = False
        self.setFixedSize(self.W, self.H)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(caption)
        self.setAccessibleName(f"Polaroid {index + 1}, {caption}")

    def _check(self) -> QRectF:
        return QRectF(self.W - 32, 8, 24, 24)

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() != Qt.LeftButton:
            return
        if self.reviewing and self._check().adjusted(-6, -6, 6, 6).contains(e.position()):
            self.keep = not self.keep
            self.update()
            self.keepToggled.emit(self.index, self.keep)
        else:
            self.clicked.emit(self.index)

    def enterEvent(self, _event):  # noqa: N802
        self._hover = True
        self.update()

    def leaveEvent(self, _event):  # noqa: N802
        self._hover = False
        self.update()

    def paintEvent(self, _event):  # noqa: N802
        t = theme.tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        area = QRectF(0, 0, self.W, self.H - 26)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t.work))
        p.drawRoundedRect(area, theme.RADIUS_TILE, theme.RADIUS_TILE)
        if self.pm is not None and not self.pm.isNull():
            p.setOpacity(1.0 if self.keep else 0.3)
            draw_fitted(p, self.pm, area.adjusted(11, 11, -11, -11))
            p.setOpacity(1.0)
        if self.selected or self._hover:
            p.setPen(QPen(theme.EDITED if self.selected else theme.SKIP, 2.5 if self.selected else 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(area.adjusted(1.25, 1.25, -1.25, -1.25), theme.RADIUS_TILE - 1, theme.RADIUS_TILE - 1)
        draw_badge(p, QPointF(20, 20), 12, str(self.index + 1), self.status if self.keep else theme.SKIP)
        if self.reviewing:
            self._paint_check(p)
        p.setPen(QColor(t.text if self.selected else t.soft))
        p.setFont(font(12, 560))
        text = QFontMetricsF(p.font()).elidedText(self.caption, Qt.ElideRight, self.W - 4)
        p.drawText(QRectF(2, self.H - 21, self.W - 4, 18), Qt.AlignLeft | Qt.AlignVCenter, text)

    def _paint_check(self, p: QPainter):
        r = self._check()
        p.setPen(Qt.NoPen if self.keep else QPen(QColor(255, 255, 255, 200), 1.5))
        p.setBrush(QColor(theme.PAPER) if self.keep else QColor(0, 0, 0, 120))
        p.drawEllipse(r)
        if self.keep:
            p.drawPixmap(r.adjusted(4, 4, -4, -4).toRect(), theme.pixmap("check", theme.INK, 16))


class HistoryRow(QAbstractButton):
    """A sidebar row: a status dot, "Scan 012", and how many were saved."""

    def __init__(self, text: str, count: int, dot: QColor, parent=None):
        super().__init__(parent)
        self.setText(text)
        self.count, self.dot, self.active = str(count), QColor(dot), False
        self.setAccessibleName(f"{text}, {count} saved")
        self.setFixedHeight(34)
        self.setAttribute(Qt.WA_Hover)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)

    def paintEvent(self, _event):  # noqa: N802
        t = theme.tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        if self.active or self.underMouse():
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t.card if self.active else t.hover))
            p.drawRoundedRect(r, 17, 17)
        p.setPen(Qt.NoPen)
        p.setBrush(self.dot)
        p.drawEllipse(QPointF(19, r.center().y()), 4, 4)
        p.setPen(QColor(t.text))
        p.setFont(font(14, 600 if self.active else 500))
        p.drawText(r.adjusted(36, 0, -40, 0), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        p.setPen(QColor(t.soft))
        p.drawText(r.adjusted(0, 0, -14, 0), Qt.AlignVCenter | Qt.AlignRight, self.count)
        if self.hasFocus():
            _focus_ring(p, r, 17)
