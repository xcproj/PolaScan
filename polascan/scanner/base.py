"""Scan source interface shared by WIA, folder-import and demo modes."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class ScannerError(Exception):
    """kind: not_found | offline | busy | warming_up | cover_open | unsupported | cancelled | other"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind

    @property
    def retryable(self) -> bool:
        return self.kind not in ("unsupported",)


@dataclass
class ScanImage:
    image: np.ndarray  # RGB uint8/uint16
    dpi: float
    source_file: Path | None = None  # set in import mode (raw is copied byte-for-byte)
    meta: dict = field(default_factory=dict)


class ScanSource:
    name = "source"
    waits_for_user = False  # True if scanning happens outside the app (import mode)

    def scan(self, cancel: threading.Event, progress=lambda msg: None) -> ScanImage:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name

    def mark_done(self, scan: ScanImage) -> None:
        """Called after a scan was saved (import mode remembers processed files)."""
