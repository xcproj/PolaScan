"""Detection overlay on the scan canvas. Read-only after a scan; editable while reviewing (drag FRAME and PHOTO
corners, add or skip Polaroids) - the review happens right on the work card, no dialog."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsPolygonItem

from ..pipeline import ScanResult
from . import theme
from .widgets import draw_badge


@dataclass
class ReviewItem:
    index: int | None  # index into result.detections, None = added by the user
    quad: np.ndarray  # FRAME corners, scan px (oriented order if from a detection)
    photo_quad: np.ndarray | None  # PHOTO corners, scan px
    keep: bool = True
    modified: bool = False  # frame corners moved
    photo_modified: bool = False  # photo corners moved


def _pen(colour, width=2.0, dash=False):
    pen = QPen(colour, width)
    pen.setCosmetic(True)
    pen.setJoinStyle(Qt.RoundJoin)
    if dash:
        pen.setStyle(Qt.CustomDashLine)
        pen.setDashPattern([4, 3])
    return pen


class _Handle(QGraphicsEllipseItem):
    def __init__(self, owner, r, fill, ring):
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.owner = owner
        self.setBrush(QBrush(fill))
        self.setPen(QPen(ring, 2))
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemSendsScenePositionChanges
                      | QGraphicsItem.ItemIgnoresTransformations)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.SizeAllCursor)
        self.setZValue(10)

    def hoverEnterEvent(self, e):
        self.setScale(1.35)
        super().hoverEnterEvent(e)

    def hoverLeaveEvent(self, e):
        self.setScale(1.0)
        super().hoverLeaveEvent(e)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.owner.handle_moved()
        return super().itemChange(change, value)


class _Poly(QGraphicsPolygonItem):
    def __init__(self, on_click=None):
        super().__init__()
        self.on_click = on_click
        if on_click is None:
            self.setAcceptedMouseButtons(Qt.NoButton)

    def mousePressEvent(self, e):
        if self.on_click and e.button() == Qt.LeftButton:
            self.on_click()
            e.accept()
        else:
            super().mousePressEvent(e)


class _Badge(QGraphicsItem):
    """The numbered circle in the middle of each Polaroid, in its status colour."""

    R = 14

    def __init__(self, text, on_click):
        super().__init__()
        self.text = text
        self.fill = QColor(theme.OK)
        self.on_click = on_click
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.setZValue(6)
        self.setCursor(Qt.PointingHandCursor)

    def boundingRect(self):
        return QRectF(-self.R - 3, -self.R - 3, 2 * self.R + 6, 2 * self.R + 6)

    def set_fill(self, c):
        self.fill = QColor(c)
        self.update()

    def paint(self, p: QPainter, opt, widget=None):
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 70), 3))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(0, 0), self.R, self.R)
        draw_badge(p, QPointF(0, 0), self.R, self.text, self.fill)

    def mousePressEvent(self, e):
        self.on_click()
        e.accept()


class _EditablePoly:
    """A polygon with 4 corner handles (constant on-screen size); handles only exist when editable."""

    def __init__(self, scene, quad, pen, z, handle=None, on_click=None):
        self.poly = _Poly(on_click)
        self.poly.setPen(pen)
        self.poly.setZValue(z)
        scene.addItem(self.poly)
        self._updating = True
        self.handles = []
        self._quad = np.asarray(quad, float).copy()
        if handle is not None:
            r, fill, ring = handle
            for p in self._quad:
                h = _Handle(self, r, fill, ring)
                h.setPos(QPointF(*p))
                scene.addItem(h)
                self.handles.append(h)
        self._updating = False
        self.on_change = None
        self.handle_moved(initial=True)

    def quad(self) -> np.ndarray:
        if self.handles:
            return np.array([[h.pos().x(), h.pos().y()] for h in self.handles])
        return self._quad

    def handle_moved(self, initial=False):
        if self._updating:
            return
        self.poly.setPolygon(QPolygonF([QPointF(*p) for p in self.quad()]))
        if not initial and self.on_change:
            self.on_change()

    def set_visible(self, poly_visible, handles_visible):
        self.poly.setVisible(poly_visible)
        for h in self.handles:
            h.setVisible(handles_visible)

    def items(self):
        return [self.poly, *self.handles]


class _DetGraphic:
    def __init__(self, scene, frame_q, photo_q, label, colour, editable, on_click):
        self.colour = QColor(colour)
        handle = (6, QColor("#FFFFFF"), self.colour) if editable else None
        self.frame = _EditablePoly(scene, frame_q, _pen(colour), 2, handle, on_click)
        self.bottom = QGraphicsLineItem()
        self.bottom.setPen(_pen(colour, 5))
        self.bottom.setZValue(2.5)
        self.bottom.setAcceptedMouseButtons(Qt.NoButton)
        scene.addItem(self.bottom)
        self.photo = None
        if photo_q is not None:
            ph = (4.5, theme.PHOTO, QColor("#0B3A66")) if editable else None
            self.photo = _EditablePoly(scene, photo_q, _pen(QColor(255, 255, 255, 150), 1.25, dash=True), 3, ph)
        self.badge = _Badge(label, on_click)
        self.badge.set_fill(colour)
        scene.addItem(self.badge)
        self.frame.on_change = self._frame_moved
        self.on_frame_change = None
        self._place()

    def _place(self):
        q = self.frame.quad()
        c = q.mean(0)
        self.badge.setPos(QPointF(c[0], c[1]))
        self.bottom.setLine(q[3][0], q[3][1], q[2][0], q[2][1])  # oriented: BR->BL is the thick border

    def _frame_moved(self):
        self._place()
        if self.on_frame_change:
            self.on_frame_change()

    def set_style(self, keep: bool, selected: bool, show_photo: bool):
        colour = self.colour if keep else theme.SKIP
        fill = QColor(colour)
        fill.setAlpha(46 if selected else 14)
        self.frame.poly.setPen(_pen(colour, 3 if selected else 2))
        self.frame.poly.setBrush(QBrush(fill))
        self.bottom.setPen(_pen(colour, 6 if selected else 4))
        self.bottom.setVisible(keep)
        self.badge.set_fill(colour)
        self.frame.set_visible(True, keep)
        if self.photo is not None:
            self.photo.set_visible(keep and show_photo, keep and show_photo and selected)

    def remove(self, scene):
        items = self.frame.items() + [self.bottom, self.badge] + (self.photo.items() if self.photo else [])
        for it in items:
            scene.removeItem(it)


class Overlay(QObject):
    """Outlines for one scan's Polaroids on a ScanView. `editable` turns on the review tools."""

    selected = Signal(int)
    changed = Signal()

    def __init__(self, view, result: ScanResult, threshold: float, editable: bool, show_dust: bool = True):
        super().__init__(view)
        self.view = view
        self.result = result
        self.s = result.preview_scale
        self.threshold = threshold
        self.editable = editable
        self.snap_edges = True
        self.items: list[ReviewItem] = []
        self._graphics: list[_DetGraphic] = []
        self._dust: list[QGraphicsEllipseItem] = []
        self.current = -1
        for i, d in enumerate(result.detections):
            self._add_item(ReviewItem(i, d.frame_quad.copy(), d.photo_quad.copy(), d.keep))
        self._mark_dust(show_dust)
        self._restyle()

    def _mark_dust(self, visible: bool):
        """A small ring around every dust speck that was filled (the scan itself is shown as scanned)."""
        pen = _pen(theme.alpha(theme.DUST, 0.85), 1.1)
        for d in self.result.detections:
            for p in d.dust:
                lo, hi = p.min(0) * self.s, p.max(0) * self.s
                c, r = (lo + hi) / 2, max(3.0, float((hi - lo).max()) / 2 + 2)
                ring = QGraphicsEllipseItem(c[0] - r, c[1] - r, 2 * r, 2 * r)
                ring.setPen(pen)
                ring.setZValue(1.5)
                ring.setAcceptedMouseButtons(Qt.NoButton)
                ring.setVisible(visible)
                self.view.scene().addItem(ring)
                self._dust.append(ring)

    @property
    def dust_count(self) -> int:
        return len(self._dust)

    def show_dust(self, on: bool):
        for ring in self._dust:
            ring.setVisible(on)

    # ------------------------------------------------------------------ status

    def status_colour(self, i: int) -> QColor:
        item = self.items[i]
        if item.index is None or item.modified or item.photo_modified:
            return QColor(theme.EDITED)
        d = self.result.detections[item.index]
        return theme.WARN if (d.needs_review or d.confidence < self.threshold) else theme.OK

    def detection(self, i: int):
        it = self.items[i]
        return None if it.index is None else self.result.detections[it.index]

    def frame_rect(self, i: int) -> QRectF:
        q = self.items[i].quad * self.s
        lo, hi = q.min(0), q.max(0)
        return QRectF(lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])

    @property
    def edited(self) -> bool:
        return any(i.modified or i.photo_modified or i.index is None for i in self.items)

    # ------------------------------------------------------------------ items

    def _add_item(self, item: ReviewItem):
        n = len(self.items)
        photo = item.photo_quad * self.s if item.photo_quad is not None else None
        self.items.append(item)
        colour = self.status_colour(n)
        g = _DetGraphic(self.view.scene(), item.quad * self.s, photo, str(n + 1), colour, self.editable,
                        lambda it=item: self.select(self.items.index(it)))
        g.on_frame_change = lambda it=item, gg=g: self._frame_moved(it, gg)
        if g.photo is not None:
            g.photo.on_change = lambda it=item, gg=g: self._photo_moved(it, gg)
        self._graphics.append(g)

    def _frame_moved(self, item, g):
        first = not item.modified
        item.modified = True
        item.quad = g.frame.quad() / self.s
        if first:
            self._recolour(self.items.index(item))
        if not item.photo_modified and g.photo is not None:
            g.photo.set_visible(False, False)  # re-detected from the new frame
        self.changed.emit()

    def _photo_moved(self, item, g):
        first = not item.photo_modified
        item.photo_modified = True
        item.photo_quad = g.photo.quad() / self.s
        if first:
            self._recolour(self.items.index(item))
        self.changed.emit()

    def _recolour(self, i):
        g = self._graphics[i]
        g.colour = self.status_colour(i)
        for h in g.frame.handles:
            h.setPen(QPen(g.colour, 2))
        self._restyle()

    def _restyle(self):
        for i, (it, g) in enumerate(zip(self.items, self._graphics)):
            g.set_style(it.keep, i == self.current, not (it.modified and not it.photo_modified))

    def select(self, i: int, focus=False):
        if not (0 <= i < len(self.items)):
            return
        self.current = i
        self._restyle()
        if focus:
            self.view.focus_on(self.frame_rect(i))
        self.selected.emit(i)

    def set_keep(self, i: int, keep: bool):
        if 0 <= i < len(self.items):
            self.items[i].keep = keep
            self._restyle()
            self.changed.emit()

    def add(self) -> int:
        """New outline at the view centre, sized like a Polaroid 600 (88 x 107 mm)."""
        c = self.view.mapToScene(self.view.viewport().rect().center())
        ppm = self.result.dpi / 25.4
        w, h = 88 * ppm, 107 * ppm
        cx, cy = c.x() / self.s, c.y() / self.s
        quad = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                         [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
        self._add_item(ReviewItem(None, quad, None, True, True))
        self.select(len(self.items) - 1)
        self.changed.emit()
        return len(self.items) - 1

    def remove(self, i: int):
        if not (0 <= i < len(self.items)):
            return
        if self.items[i].index is None:  # user-added: delete outright
            self._graphics[i].remove(self.view.scene())
            del self.items[i], self._graphics[i]
            for n, g in enumerate(self._graphics):
                g.badge.text = str(n + 1)
                g.badge.update()
            self.current = min(self.current, len(self.items) - 1)
            self._restyle()
            self.changed.emit()
        else:
            self.set_keep(i, False)
