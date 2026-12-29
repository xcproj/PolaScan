"""The few things that need the operating system: sounds, folders, the title bar and the motion preference."""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import QApplication, QWidget

log = logging.getLogger(__name__)

_SOUNDS = {"done": "SystemAsterisk", "attention": "SystemExclamation", "error": "SystemHand"}


def chime(kind: str):
    """Play the system sound for "done", "attention" or "error"."""
    if sys.platform == "win32":
        import winsound
        try:
            winsound.PlaySound(_SOUNDS[kind], winsound.SND_ALIAS | winsound.SND_ASYNC)
            return
        except RuntimeError:
            log.debug("no system sound for %s", kind)
    QApplication.beep()


def open_folder(path: str | Path) -> bool:
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def animations_enabled() -> bool:
    """False when Windows' "Animation effects" setting is off."""
    if sys.platform != "win32":
        return True
    enabled = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(enabled.value)


def paint_title_bar(window: QWidget, colour: str, dark: bool):
    """Windows 11: give the title bar the page's colour, so the window reads as one surface."""
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return
    c = QColor(colour)
    ref = c.red() | (c.green() << 8) | (c.blue() << 16)
    # immersive dark mode, caption colour, border colour; older versions of Windows ignore what they don't know
    for attribute, value in ((20, int(dark)), (35, ref), (34, ref)):
        v = ctypes.c_int(value)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(window.winId())), attribute,
                                                   ctypes.byref(v), ctypes.sizeof(v))
