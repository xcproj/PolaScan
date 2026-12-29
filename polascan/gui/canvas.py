"""The work card: a dark canvas of dots with the scan on it."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QFrame, QGraphicsScene, QGraphicsView

from ..imageio import downscale, to_uint8
from . import dots, system, theme
from .theme import font

GRID = 14  # px between background dots


def to_qpixmap(rgb: np.ndarray, max_side: int | None = None) -> QPixmap:
    img = downscale(rgb, max_side) if max_side else to_uint8(rgb)
    img = np.ascontiguousarray(img[..., :3])
    h, w = img.shape[:2]
    return QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class ScanView(QGraphicsView):
    """Shows the whole scan until you zoom with the wheel. Drag empty space to pan, double-click it to see
    everything again."""

    MARGIN = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAccessibleName("Scan")
        self._picture = None
        self._fitted = True
        self._title = self._text = ""
        self._light: float | None = None  # the scanning light, 0 to 1 down the mark
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ content

    def set_image(self, rgb: np.ndarray | None):
        self.scene().clear()
        self._picture = None
        if rgb is not None:
            self._picture = self.scene().addPixmap(to_qpixmap(rgb))
            self._picture.setTransformationMode(Qt.SmoothTransformation)
            self._picture.setZValue(-10)
            r = self._picture.boundingRect()
            self.scene().setSceneRect(r.adjusted(-r.width(), -r.height(), r.width(), r.height()))
        self.setDragMode(QGraphicsView.ScrollHandDrag if self._picture else QGraphicsView.NoDrag)
        self.fit()
        self.viewport().update()

    def has_image(self) -> bool:
        return self._picture is not None

    def set_empty(self, title: str, text: str = ""):
        """What to say when there is no scan."""
        self._title, self._text = title, text
        self.viewport().update()

    def set_scanning(self, on: bool):
        """Run the light down the mark while there is nothing else to look at."""
        if on == (self._light is not None):
            return
        self._light = 0.0 if on else None
        if on and system.animations_enabled():
            self._timer.start()
        else:
            self._timer.stop()
        self.viewport().update()

    def _tick(self):
        self._light = (self._light + 0.011) % 1.0
        if self._picture is None:
            self.viewport().update()

    # ------------------------------------------------------------------ zoom

    def _fit_scale(self) -> float:
        r = self._picture.boundingRect()
        w, h = self.viewport().width() - 2 * self.MARGIN, self.viewport().height() - 2 * self.MARGIN
        return max(1e-3, min(w / r.width(), h / r.height()))

    def fit(self):
        self._fitted = True
        if self._picture is None:
            return
        self.resetTransform()
        s = self._fit_scale()
        self.scale(s, s)
        self.centerOn(self._picture.boundingRect().center())

    def focus_on(self, rect: QRectF):
        """Bring a Polaroid into view without changing the zoom."""
        if not self.mapToScene(self.viewport().rect()).boundingRect().contains(rect):
            self.centerOn(rect.center())

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        if self._fitted:
            self.fit()

    def wheelEvent(self, e):  # noqa: N802
        delta = e.angleDelta().y()
        if self._picture is None or not delta:
            return
        now = self.transform().m11()
        target = max(self._fit_scale() * 0.6, min(40.0, now * 1.15 ** (delta / 120)))
        self._fitted = False
        self.scale(target / now, target / now)

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        if self.itemAt(e.position().toPoint()) in (None, self._picture):
            self.fit()
        super().mouseDoubleClickEvent(e)

    # ------------------------------------------------------------------ painting

    def drawBackground(self, p: QPainter, _rect):  # noqa: N802
        p.save()
        p.resetTransform()
        area = QRectF(self.viewport().rect())
        p.fillRect(area, QColor(theme.tokens().work))
        tile = dots.grid_tile(GRID, QColor(255, 255, 255, 30), self.devicePixelRatioF())
        p.drawTiledPixmap(area, tile, QPointF(-(area.width() % GRID) / 2, -(area.height() % GRID) / 2))
        p.restore()

    def drawForeground(self, p: QPainter, _rect):  # noqa: N802
        p.save()
        p.resetTransform()
        p.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.viewport().rect())
        if self._picture is None:
            self._paint_empty(p, area)
        # Cut the corners round by painting the page over them. The shape ends on a whole screen pixel, because at
        # 125 % scaling half a pixel would be left as a thin line.
        dpr = self.devicePixelRatioF()
        whole = QRectF(0, 0, math.floor(area.width() * dpr) / dpr, math.floor(area.height() * dpr) / dpr)
        outside, inside = QPainterPath(), QPainterPath()
        outside.addRect(area.adjusted(-2, -2, 2, 2))
        inside.addRoundedRect(whole, theme.RADIUS_CARD, theme.RADIUS_CARD)
        p.fillPath(outside.subtracted(inside), QColor(theme.tokens().bg))
        p.restore()

    def _paint_empty(self, p: QPainter, area: QRectF):
        c = area.center()
        words = bool(self._title) and self._light is None
        mark = QPointF(c.x(), c.y() - (70 if words else 0))
        halo = QRectF(mark.x() - 112, mark.y() - 132, 224, 264)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.tokens().work))  # clear the grid behind the mark
        p.drawRoundedRect(halo, 24, 24)
        dots.draw_mark(p, mark, GRID, QColor(theme.PAPER), QColor(255, 255, 255, 120), QColor("#2D8CFF"), self._light)
        if not words:
            return
        band = QRectF(area.left() + 30, c.y() + 70, area.width() - 60, 40)
        p.setPen(QColor(theme.PAPER))
        p.setFont(font(27, 640))
        p.drawText(band, Qt.AlignCenter, self._title)
        if self._text:
            p.setPen(QColor(255, 255, 255, 165))
            p.setFont(font(15, 450))
            p.drawText(band.translated(0, 42), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self._text)
