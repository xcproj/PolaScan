"""The arrange window: put a session's Polaroids in the order things happened, then make copies to share.

The order is saved to <session>/order.json on every change (see polascan/arrange.py).
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QDate, QItemSelectionModel, QObject, QPoint, QRectF, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCalendarWidget, QFrame, QHBoxLayout, QLineEdit, QListView,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton, QStyle, QStyledItemDelegate,
                               QVBoxLayout, QWidget)

from .. import arrange, imageio
from . import system, theme
from .jobs import Job
from .theme import font
from .widgets import PicturePreview, Segmented, draw_fitted, heading, label, pill, recolour_icons, strong_button

log = logging.getLogger(__name__)

THUMB = 520  # cached thumbnail size (longest side, px)
TILE_W, TILE_H = 138, 196  # grid cell
ROLE = Qt.UserRole + 1
DAY_COLOURS = ("#4C9BFF", "#2BD48F", "#FFB514", "#FF6A55", "#A57BFF", "#38C6E0", "#FF7FC0", "#B4DB4A", "#FF9142",
               "#8492FF")
NO_DAY = "#4A4D53"
EXPORT_KINDS = (("frames",), ("photos",), ("frames", "photos"))


def _load_thumb(root: Path, n: int) -> QImage:
    """The Polaroid's thumbnail, made on first use and kept in <session>/.thumbs."""
    src = root / "frames" / f"polaroid_{n:04d}_frame.tif"
    path = root / ".thumbs" / f"polaroid_{n:04d}_frame.jpg"
    if path.exists() and path.stat().st_mtime >= src.stat().st_mtime:
        img = QImage(str(path))
        if not img.isNull():
            return img
    scan, _ = imageio.load_scan(src)
    small = np.ascontiguousarray(imageio.downscale(scan, THUMB))
    path.parent.mkdir(exist_ok=True)
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        path.write_bytes(jpeg.tobytes())  # not cv2.imwrite, which can't write to every Windows folder name
    h, w = small.shape[:2]
    return QImage(small.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def day_label(day: str, short=False) -> str:
    if not day:
        return "No day"
    d = dt.date.fromisoformat(day)
    text = f"{d:%b} {d.day}" if short else f"{d:%A}, {d:%B} {d.day}"
    return text if d.year == dt.date.today().year else f"{text}, {d.year}"


class _ThumbSignals(QObject):
    ready = Signal(int, QImage)


class DayPicker(QPushButton):
    """A button with the day on it. Pressing it opens a calendar."""

    picked = Signal(str)  # ISO date, or "" for no day

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pill")
        self.setFont(font(13, 600))
        self.setCursor(Qt.PointingHandCursor)
        self.day = ""
        self._popup = QFrame(self, Qt.Popup)
        self._popup.setObjectName("card")
        self._calendar = QCalendarWidget()
        self._calendar.setFont(font(13, 500))
        self._calendar.setVerticalHeaderFormat(QCalendarWidget.NoVerticalHeader)
        self._calendar.clicked.connect(lambda d: self._pick(d.toString(Qt.ISODate)))
        clear = pill("No day")
        clear.clicked.connect(lambda: self._pick(""))
        lay = QVBoxLayout(self._popup)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(self._calendar)
        lay.addWidget(clear)
        self.clicked.connect(self._open)
        self.show_day("")

    def show_day(self, day: str | None):
        """None when the selected Polaroids are from different days."""
        self.day = day or ""
        self.setText("Several days" if day is None else day_label(day))

    def _open(self):
        self._calendar.setSelectedDate(QDate.fromString(self.day, Qt.ISODate) if self.day else QDate.currentDate())
        self._popup.adjustSize()
        self._popup.move(self.mapToGlobal(QPoint(0, self.height() + 4)))
        self._popup.show()

    def _pick(self, day: str):
        self._popup.hide()
        self.picked.emit(day)


class TileDelegate(QStyledItemDelegate):
    """The picture, a line in its day's colour, its place in the order and its number."""

    def __init__(self, window: ArrangeWindow):
        super().__init__(window)
        self.window = window

    def sizeHint(self, _option, _index):  # noqa: N802
        return QSize(TILE_W, TILE_H)

    def paint(self, p: QPainter, option, index):
        item: arrange.Item = index.data(ROLE)
        r = QRectF(option.rect).adjusted(5, 5, -5, -5)
        selected = bool(option.state & QStyle.State_Selected)
        hovered = bool(option.state & QStyle.State_MouseOver)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(theme.EDITED, 2.5) if selected else Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 34 if selected else 26 if hovered else 15))
        p.drawRoundedRect(r, theme.RADIUS_TILE, theme.RADIUS_TILE)
        inner = r.adjusted(10, 10, -10, -9)
        picture = QRectF(inner.left(), inner.top(), inner.width(), inner.height() - 48)
        pm = self.window.pixmaps.get(item.polaroid)
        if pm is not None:
            draw_fitted(p, pm, picture)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.window.day_colour(item.day)))
        p.drawRoundedRect(QRectF(inner.left(), inner.bottom() - 39, inner.width(), 4), 2, 2)
        p.setPen(QColor("#F5F5F3"))
        p.setFont(font(13, 640))
        line = QRectF(inner.left(), inner.bottom() - 32, inner.width(), 16)
        p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter, str(index.row() + 1))
        p.setPen(QColor("#A3A3A9"))
        p.setFont(font(12, 500))
        p.drawText(line, Qt.AlignRight | Qt.AlignVCenter, f"#{item.polaroid:04d}")
        words = " · ".join(filter(None, (day_label(item.day, short=True) if item.day else "", item.note)))
        p.drawText(line.translated(0, 16), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetricsF(p.font()).elidedText(words, Qt.ElideRight, inner.width()))
        p.restore()


class Grid(QListWidget):
    """Wrapping grid whose items reorder by drag and drop. The drop is handled here (not by Qt's InternalMove,
    which is unreliable in a wrapping list): the selection lands before or after the tile under the cursor."""

    reordered = Signal()
    MIME = "application/x-qabstractitemmodeldatalist"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.ListMode)
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QListView.Adjust)
        self.setUniformItemSizes(True)
        self.setGridSize(QSize(TILE_W, TILE_H))
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDropIndicatorShown(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(24)
        self.setMouseTracking(True)
        self.setAccessibleName("Polaroids in order")

    def _ours(self, e) -> bool:
        return e.source() in (self, None) and e.mimeData().hasFormat(self.MIME)

    def dragEnterEvent(self, e):  # noqa: N802
        if self._ours(e):
            e.setDropAction(Qt.MoveAction)
            e.accept()
        else:
            e.ignore()

    def dragMoveEvent(self, e):  # noqa: N802
        super().dragMoveEvent(e)
        if self._ours(e):
            e.setDropAction(Qt.MoveAction)
            e.accept()
        else:
            e.ignore()

    def drop_row(self, pos) -> int:
        idx = self.indexAt(pos)
        if not idx.isValid():
            return self.count()
        return idx.row() + (1 if pos.x() > self.visualRect(idx).center().x() else 0)

    def move_selected(self, row: int):
        sel = sorted(self.selectedItems(), key=self.row)
        if not sel:
            return
        row -= sum(1 for w in sel if self.row(w) < row)
        for w in sorted(sel, key=self.row, reverse=True):
            self.takeItem(self.row(w))
        for k, w in enumerate(sel):
            self.insertItem(row + k, w)
            w.setSelected(True)
        self.setCurrentItem(sel[0], QItemSelectionModel.NoUpdate)
        self.reordered.emit()

    def dropEvent(self, e):  # noqa: N802
        if not self._ours(e):
            e.ignore()
            return
        self.move_selected(self.drop_row(e.position().toPoint()))
        e.setDropAction(Qt.IgnoreAction)  # we moved the items; tell the drag not to delete the originals
        e.accept()
        self.viewport().update()


class ArrangeWindow(QWidget):
    def __init__(self, root: str | Path, parent=None):
        super().__init__(parent, Qt.Window)
        self.root = Path(root)
        self.setWindowTitle(f"Arrange {self.root.name}")
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground)
        self.resize(1360, 900)
        self.setMinimumSize(900, 640)
        self.pixmaps: dict[int, QPixmap] = {}
        self._day_colours: dict[str, str] = {}
        self._stop_thumbs = threading.Event()
        self._job: Job | None = None  # the export that's running
        self._thumb_signals = _ThumbSignals()
        self._thumb_signals.ready.connect(self._thumb_ready)
        self._build()
        self._fill(arrange.load(self.root))
        self._start_thumbs()

    # ------------------------------------------------------------------ building

    def _build(self):
        sort = pill("Sort by day", "layers")
        sort.setToolTip("Groups them by day. The order within each day stays as it is.")
        sort.clicked.connect(self.sort_by_day)
        self.count = label("", 13, 450, "soft")
        bar = QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(label("Arrange", 22, 660))
        bar.addWidget(self.count)
        bar.addStretch(1)
        bar.addWidget(sort)
        self.grid = Grid()
        self.grid.setItemDelegate(TileDelegate(self))
        self.grid.reordered.connect(self._changed)
        self.grid.itemSelectionChanged.connect(self._selection_changed)
        left = QVBoxLayout()
        left.setSpacing(10)
        left.addLayout(bar)
        left.addWidget(self.grid, 1)
        left.addWidget(label("Drag them into the order things happened. Shift or Ctrl picks several, and Ctrl with "
                             "the arrow keys moves them along.", 13, 450, "soft"))

        self.preview = PicturePreview("Pick a Polaroid")
        self.selected = label("", 14, 620)
        self.day = DayPicker()
        self.day.setToolTip("When it was taken. It goes in the copy's description.")
        self.day.picked.connect(self.set_day)
        self.note = QLineEdit()
        self.note.setFont(font(13, 500))
        self.note.setAccessibleName("Note")
        self.note.editingFinished.connect(self._set_note)
        self.kind = Segmented(["Frame", "Photo", "Both"], "What to copy", on_page=True)
        self.kind.setToolTip("Frame is the whole Polaroid with its border. Photo is just the picture.")
        self.album = QLineEdit()
        self.album.setFont(font(13, 500))
        self.album.setAccessibleName("Album name")
        self.album.setPlaceholderText("Album name, if you like")
        self.album.setText(self.root.name)
        self.export_button = strong_button("Save copies to share", "export")
        self.export_button.clicked.connect(self.export)
        self.status = label("", 13, 450, "soft", wrap=True)

        side = QWidget()
        side.setObjectName("onPage")
        side.setFixedWidth(340)
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        v.addWidget(self.preview, 1)
        for w, gap in ((self.selected, 4), (heading("Day"), 8), (self.day, 0), (heading("Note"), 6), (self.note, 0),
                       (heading("Copies"), 14), (self.kind, 0), (self.album, 0), (self.export_button, 4),
                       (self.status, 0)):
            v.addSpacing(gap)
            v.addWidget(w)
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(18)
        root.addLayout(left, 1)
        root.addWidget(side)
        QShortcut(QKeySequence("Ctrl+Left"), self, lambda: self.nudge(-1))
        QShortcut(QKeySequence("Ctrl+Right"), self, lambda: self.nudge(1))
        QShortcut(QKeySequence.Close, self, self.close)
        self.restyle()

    def restyle(self):
        t = theme.tokens()
        self.grid.setStyleSheet(f"QListWidget {{ background: {t.work}; border: none; padding: 10px; "
                                f"border-radius: {theme.RADIUS_CARD}px; }}")
        recolour_icons(self)
        system.paint_title_bar(self, t.bg, t.dark)

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        self.grid.setFocus()
        system.paint_title_bar(self, theme.tokens().bg, theme.tokens().dark)

    # ------------------------------------------------------------------ the order

    def items(self) -> list[arrange.Item]:
        return [self.grid.item(i).data(ROLE) for i in range(self.grid.count())]

    def _fill(self, items: list[arrange.Item]):
        self.grid.clear()
        for it in items:
            w = QListWidgetItem()
            w.setData(ROLE, it)
            w.setSizeHint(QSize(TILE_W, TILE_H))
            w.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled)
            w.setData(Qt.AccessibleTextRole, f"Polaroid {it.polaroid}")
            self.grid.addItem(w)
        self._refresh_days()
        self.count.setText(f"{len(items):,} Polaroid{'' if len(items) == 1 else 's'} in {self.root.name}")
        self.export_button.setEnabled(bool(items))
        if items:
            self.grid.setCurrentRow(0)

    def day_colour(self, day: str) -> str:
        return self._day_colours.get(day, NO_DAY)

    def _refresh_days(self):
        days = sorted({it.day for it in self.items() if it.day})
        self._day_colours = {d: DAY_COLOURS[i % len(DAY_COLOURS)] for i, d in enumerate(days)}

    def _changed(self):
        self.grid.viewport().update()
        try:
            arrange.save(self.root, self.items())
        except OSError as e:
            log.exception("could not save the order")
            self.status.setText(f"The order couldn't be saved: {e.strerror or e}")
        else:
            self.status.setText("Order saved.")

    def _selected_items(self) -> list[QListWidgetItem]:
        return sorted(self.grid.selectedItems(), key=self.grid.row)

    def _selection_changed(self):
        chosen = self._selected_items()
        self.day.setEnabled(bool(chosen))
        self.note.setEnabled(bool(chosen))
        items = [w.data(ROLE) for w in chosen]
        days, notes = {it.day for it in items}, {it.note for it in items}
        self.preview.set_pixmap(self.pixmaps.get(items[-1].polaroid) if items else None)
        self.day.show_day(None if len(days) > 1 else next(iter(days), ""))
        self.note.setText(notes.pop() if len(notes) == 1 else "")
        self.note.setPlaceholderText("Several notes" if len(notes) > 1 else "What was going on?")
        if len(items) == 1:
            self.selected.setText(f"#{items[0].polaroid:04d}, {self.grid.row(chosen[0]) + 1} of {self.grid.count()}")
        else:
            self.selected.setText(f"{len(items)} selected" if items else "")

    def set_day(self, day: str):
        for w in self._selected_items():
            w.data(ROLE).day = day
        self.day.show_day(day)
        self._refresh_days()
        self._changed()

    def _set_note(self):
        chosen, text = self._selected_items(), self.note.text().strip()
        if len(chosen) > 1 and not text:  # just passing through; don't clear several different notes
            return
        changed = [w for w in chosen if w.data(ROLE).note != text]
        for w in changed:
            w.data(ROLE).note = text
        if changed:
            self._changed()

    def sort_by_day(self):
        keep = {w.data(ROLE).polaroid for w in self.grid.selectedItems()}
        self._fill(sorted(self.items(), key=lambda it: it.day or "9999"))  # a stable sort
        for i in range(self.grid.count()):
            self.grid.item(i).setSelected(self.grid.item(i).data(ROLE).polaroid in keep)
        self._changed()

    def nudge(self, by: int):
        chosen = self._selected_items()
        if not chosen:
            return
        first, last = self.grid.row(chosen[0]), self.grid.row(chosen[-1])
        if (by < 0 and first == 0) or (by > 0 and last == self.grid.count() - 1):
            return
        self.grid.move_selected(first + by if by < 0 else last + 1 + by)
        self.grid.scrollToItem(chosen[0])

    # ------------------------------------------------------------------ thumbnails

    def _start_thumbs(self):
        numbers = [it.polaroid for it in self.items()]
        root, ready, stop = self.root, self._thumb_signals.ready, self._stop_thumbs

        def load(n: int):
            if stop.is_set():
                return
            try:
                ready.emit(n, _load_thumb(root, n))
            except Exception:  # one unreadable file shouldn't stop the others
                log.exception("no thumbnail for Polaroid %d", n)

        def work():
            with ThreadPoolExecutor(max(2, min(8, (os.cpu_count() or 4) - 1))) as pool:
                list(pool.map(load, numbers))

        threading.Thread(target=work, daemon=True).start()

    def _thumb_ready(self, n: int, img: QImage):
        self.pixmaps[n] = QPixmap.fromImage(img)
        self.grid.viewport().update()
        chosen = self._selected_items()
        if chosen and chosen[-1].data(ROLE).polaroid == n:
            self.preview.set_pixmap(self.pixmaps[n])

    # ------------------------------------------------------------------ copies

    def export(self):
        if self._job is not None:
            return
        self._set_note()
        kinds = EXPORT_KINDS[self.kind.currentIndex()]
        out = self.root / arrange.OUT_DIR
        if any((out / k).is_dir() and any((out / k).iterdir()) for k in kinds):
            sure = QMessageBox.question(self, "Save copies", "Replace the copies you made before?\n\n"
                                                             "Your scans aren't touched.")
            if sure != QMessageBox.Yes:
                return
        items = [arrange.Item(i.polaroid, i.day, i.note) for i in self.items()]
        album = self.album.text().strip()
        self.export_button.setEnabled(False)
        self._job = Job(lambda cancel, progress: arrange.export(self.root, items, kinds, album, cancel=cancel,
                                                                progress=progress))
        self._job.signals.progress.connect(self.status.setText)
        self._job.signals.done.connect(lambda out: self._exported(out / kinds[0], len(items)))
        self._job.signals.failed.connect(self._export_failed)
        QThreadPool.globalInstance().start(self._job)

    def _exported(self, folder: Path, n: int):
        self._job = None
        self.export_button.setEnabled(True)
        self.status.setText(f"Saved copies of {n}. They're dated today, a minute apart, so photo apps keep them in "
                            "this order.")
        system.open_folder(folder)

    def _export_failed(self, e: Exception, tb: str):
        log.error("export failed: %s\n%s", e, tb)
        self._job = None
        self.export_button.setEnabled(True)
        self.status.setText(f"The copies couldn't be saved: {getattr(e, 'strerror', None) or e}")

    def closeEvent(self, e):  # noqa: N802
        self._set_note()  # in case it's still being typed
        self._stop_thumbs.set()
        if self._job is not None:
            self._job.cancel.set()
            for signal in (self._job.signals.done, self._job.signals.failed, self._job.signals.progress):
                signal.disconnect()
            self._job = None
        super().closeEvent(e)
