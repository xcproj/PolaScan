"""Import mode: wait for new scan files (e.g. from VueScan) in a watched folder."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ..imageio import SCAN_EXTENSIONS, load_scan
from .base import ScanImage, ScannerError, ScanSource


class FolderImportSource(ScanSource):
    name = "Import folder (VueScan etc.)"
    waits_for_user = True

    def __init__(self, folder: str | Path, already_done: list[str] | None = None,
                 default_dpi: float = 1200.0, settle_s: float = 2.0):
        self.folder = Path(folder)
        self.done = {str(Path(p).resolve()).lower() for p in (already_done or [])}
        self.default_dpi = default_dpi
        self.settle_s = settle_s

    def describe(self) -> str:
        return f"Watching {self.folder}"

    def _pending(self) -> list[Path]:
        files = [p for p in self.folder.iterdir()
                 if p.is_file() and p.suffix.lower() in SCAN_EXTENSIONS and not p.name.startswith(".")
                 and str(p.resolve()).lower() not in self.done]
        return sorted(files, key=lambda p: p.stat().st_mtime)

    def _stable(self, p: Path, cancel: threading.Event) -> bool:
        """File finished writing: size unchanged for settle_s and openable."""
        try:
            last = p.stat().st_size
            t_end = time.monotonic() + self.settle_s
            while time.monotonic() < t_end:
                if cancel.is_set():
                    return False
                time.sleep(0.25)
                size = p.stat().st_size
                if size != last:
                    last, t_end = size, time.monotonic() + self.settle_s
            with open(p, "rb"):
                return last > 0
        except OSError:
            return False

    def scan(self, cancel: threading.Event, progress=lambda msg: None) -> ScanImage:
        if not self.folder.is_dir():
            raise ScannerError("not_found", f"Import folder does not exist:\n{self.folder}")
        progress(f"Waiting for a new scan file in {self.folder} ...")
        while not cancel.is_set():
            for p in self._pending():
                if not self._stable(p, cancel):
                    continue
                progress(f"Loading {p.name} ...")
                try:
                    img, dpi = load_scan(p)
                except Exception as e:  # half-written or unsupported
                    raise ScannerError("other", f"Could not read {p.name}: {e}")
                meta = {"file": p.name}
                if dpi is None:
                    dpi = self.default_dpi
                    meta["dpi_assumed"] = True
                return ScanImage(img, dpi, source_file=p, meta=meta)
            time.sleep(1.0)
        raise ScannerError("cancelled", "Stopped waiting for a scan file")

    def mark_done(self, scan: ScanImage) -> None:
        if scan.source_file is not None:
            self.done.add(str(Path(scan.source_file).resolve()).lower())
