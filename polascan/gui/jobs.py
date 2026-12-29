"""Background work that reports back to the GUI thread."""

from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QObject, QRunnable, Signal


class _Signals(QObject):
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(object, str)  # the exception and its traceback


class Job(QRunnable):
    """Runs fn(cancel_event, progress, *args) on a thread pool."""

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args
        self.cancel = threading.Event()
        self.signals = _Signals()
        self.setAutoDelete(False)  # the window keeps a reference until the result has arrived

    def run(self):
        try:
            result = self.fn(self.cancel, self.signals.progress.emit, *self.args)
        except Exception as e:
            self.signals.failed.emit(e, traceback.format_exc())
        else:
            self.signals.done.emit(result)
