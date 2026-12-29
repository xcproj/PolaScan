"""Draw the app icon (assets/polascan.png + .ico) a Polaroid with a blue dot on a blue rounded tile.

    python tools/make_icon.py
"""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]

from PIL import Image  # noqa: E402
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter  # noqa: E402


def draw_polaroid(p: QPainter, r: QRectF):
    w = min(r.width(), r.height() / 1.2)
    frame = QRectF(r.center().x() - w / 2, r.center().y() - w * 0.6, w, w * 1.2)
    side = w * 0.09
    picture = QRectF(frame.left() + side, frame.top() + side, w - 2 * side, w - 2 * side)
    dot = picture.width() * 0.28
    p.setBrush(QColor("#FFFFFF"))
    p.drawRoundedRect(frame, w * 0.08, w * 0.08)
    p.setBrush(QColor("#14161C"))
    p.drawRoundedRect(picture, w * 0.025, w * 0.025)
    p.setBrush(QColor("#2D8CFF"))
    p.drawEllipse(picture.center(), dot, dot)


def render(size: int) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 1024
    tile = QRectF(40 * s, 40 * s, 944 * s, 944 * s)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#0A7CFF"))
    p.drawRoundedRect(tile, 210 * s, 210 * s)
    draw_polaroid(p, tile.adjusted(230 * s, 150 * s, -230 * s, -150 * s))
    p.end()
    return img


def main():
    QGuiApplication([])
    big = render(1024)
    png = ROOT / "assets" / "polascan.png"
    render(256).save(str(png))
    tmp = ROOT / "build" / "icon_1024.png"
    tmp.parent.mkdir(exist_ok=True)
    big.save(str(tmp))
    Image.open(tmp).save(ROOT / "assets" / "polascan.ico",
                         sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", png, "and polascan.ico")


if __name__ == "__main__":
    main()
