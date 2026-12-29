"""The Polaroids found on the current scan: a large preview of the selected one and a tile for each."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from ..flags import describe_flags
from ..formats import Format, by_key
from .review import Overlay
from .widgets import CropTile, PicturePreview, Segmented, icon_button, label

COLUMNS = 3


class Results(QWidget):
    selected = Signal(int)
    keep_toggled = Signal(int, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tiles: list[CropTile] = []
        self._overlay: Overlay | None = None
        self._thumbs: list[tuple] = []  # (frame, photo) pixmaps per detection
        self._numbers: dict[int, int] | None = None  # detection index -> Polaroid number, once saved
        self._formats: list[Format] = []
        self._current = -1

        head = QHBoxLayout()
        head.setSpacing(0)
        self.previous = icon_button("chevron-left", "Previous Polaroid (←)")
        self.next = icon_button("chevron-right", "Next Polaroid (→)")
        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.position = label("", 14, 600)
        self.which = Segmented(["Frame", "Photo"], "Preview", on_page=True)
        self.which.setFixedWidth(150)
        self.which.setToolTip("The whole Polaroid, or just the picture. Both are saved.")
        self.which.currentIndexChanged.connect(lambda _: self._show_crop())
        head.addWidget(self.previous)
        head.addWidget(self.next)
        head.addSpacing(6)
        head.addWidget(self.position, 1)
        head.addWidget(self.which)
        self.preview = PicturePreview("The new crop appears once you press Save")
        self.name = label("", 14, 620)
        self.detail = label("", 13, 450, "soft", wrap=True)
        self.warning = label("", 13, 560, "warn", wrap=True)
        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 6, 0, 2)
        self._grid.setHorizontalSpacing(9)
        self._grid.setVerticalSpacing(8)
        self._grid.setAlignment(Qt.AlignLeft | Qt.AlignTop)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        v.addLayout(head)
        v.addSpacing(6)
        v.addWidget(self.preview, 1)
        v.addSpacing(6)
        for w in (self.name, self.detail, self.warning):
            w.setContentsMargins(4, 0, 4, 0)
            v.addWidget(w)
        v.addLayout(self._grid)
        self.hide()

    # ------------------------------------------------------------------ content

    def show_scan(self, overlay: Overlay | None, thumbs=(), numbers: dict[int, int] | None = None, formats=()):
        self._overlay, self._thumbs, self._numbers, self._formats = overlay, list(thumbs), numbers, list(formats)
        self._current = -1
        self.rebuild()

    def rebuild(self):
        """Make the tiles again, after Polaroids were added or removed."""
        for tile in self.tiles:
            self._grid.removeWidget(tile)
            tile.hide()
            tile.deleteLater()
        self.tiles = []
        ov = self._overlay
        items = ov.items if ov else []
        for i, item in enumerate(items):
            tile = CropTile(i, self._pixmap(i, 0), self._caption(i), ov.status_colour(i), item.keep, ov.editable)
            tile.clicked.connect(self.selected)
            tile.keepToggled.connect(self.keep_toggled)
            self._grid.addWidget(tile, i // COLUMNS, i % COLUMNS)
            self.tiles.append(tile)
        self.setVisible(bool(items))
        self.previous.setEnabled(len(items) > 1)
        self.next.setEnabled(len(items) > 1)

    def refresh(self):
        """Follow the overlay after a corner was dragged or a Polaroid was skipped."""
        for i, (tile, item) in enumerate(zip(self.tiles, self._overlay.items)):
            tile.keep, tile.status = item.keep, self._overlay.status_colour(i)
            tile.update()
        self._show_crop()

    @property
    def current(self) -> int:
        return self._current

    def select(self, i: int):
        self._current = i if 0 <= i < len(self.tiles) else -1
        for k, tile in enumerate(self.tiles):
            tile.selected = k == self._current
            tile.update()
        self.position.setText(f"{self._current + 1} of {len(self.tiles)}" if self._current >= 0 else "")
        self._show_crop()

    def step(self, by: int):
        if self.tiles:
            self.selected.emit((self._current + by) % len(self.tiles) if self._current >= 0 else 0)

    # ------------------------------------------------------------------ one Polaroid

    def _pixmap(self, i: int, kind: int):
        index = self._overlay.items[i].index
        return self._thumbs[index][kind] if index is not None and index < len(self._thumbs) else None

    def _format_name(self, key: str | None, short=False) -> str:
        f = by_key(self._formats, key)
        if f is None:
            return "Unknown size"
        name = f.name.split(" / ")[0]
        return name.removeprefix("Polaroid ").removeprefix("Instax ") if short else name

    def _caption(self, i: int) -> str:
        d = self._overlay.detection(i)
        if d is None:
            return "Added by you"
        if self._numbers is None:
            return self._format_name(d.format_key)
        number = self._numbers.get(self._overlay.items[i].index)
        return f"#{number:04d}  {self._format_name(d.format_key, short=True)}" if number else "Skipped"

    def _show_crop(self):
        if self._current < 0:
            self._describe(None)
            return
        item, d = self._overlay.items[self._current], self._overlay.detection(self._current)
        if d is None or item.modified or item.photo_modified:
            self._describe(None, "Added by you" if d is None else "Edited",
                           "It's cropped again when you press Save, and you get to check it first.")
            return
        photo = self.which.currentIndex() == 1
        number = (self._numbers or {}).get(item.index)
        name = self._format_name(d.format_key)
        size = d.metrics.get("photo_px" if photo else "frame_px")
        turned = (d.rotation_deg + 180) % 360 - 180
        facts = [f"{size[0]} × {size[1]} px"] if size else []
        facts += [f"turned {abs(turned):.1f}°", f"{d.confidence:.0%} sure"]
        flags = describe_flags(d.flags)
        self._describe(self._pixmap(self._current, int(photo)), f"#{number:04d}  {name}" if number else name,
                       "  ·  ".join(facts),
                       "This one won't be saved." if not item.keep else flags[:1].upper() + flags[1:])

    def _describe(self, pixmap, name="", detail="", warning=""):
        self.preview.set_pixmap(pixmap)
        for lab, text in ((self.name, name), (self.detail, detail), (self.warning, warning)):
            lab.setText(text)
            lab.setVisible(bool(text))
