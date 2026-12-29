"""A scanner that isn't there, to try the whole workflow without hardware."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import synth
from .base import ScanImage, ScannerError, ScanSource

BEDS = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])) / "assets" / "demo"
BED_WIDTH_MM = 216.0  # the width of the glass these were scanned on
DPI = 200.0


def load_bed(path: Path, dpi: float = DPI) -> np.ndarray:
    """One of the bundled scans, at `dpi`. They are stored small, so this makes them larger, not sharper."""
    width = round(BED_WIDTH_MM / 25.4 * dpi)
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)).copy()


class DemoSource(ScanSource):
    """With the white lid, real Polaroids in turn. With black paper, or a `seed`, made-up ones."""

    name = "Demo"
    _next_bed = 0  # shared, so every scan of a run shows the next one

    def __init__(self, dpi: float = 300.0, background: str = "light", seed: int | None = None, delay: float = 1.5):
        self.dpi = dpi
        self.background = background
        self.delay = delay
        self.beds = sorted(BEDS.glob("*.webp")) if background == "light" and seed is None else []
        self.seed = seed if seed is not None else int(time.time()) % 100000

    def scan(self, cancel: threading.Event, progress=lambda msg: None) -> ScanImage:
        progress("Pretending to scan...")
        t_end = time.monotonic() + self.delay
        while time.monotonic() < t_end:
            if cancel.is_set():
                raise ScannerError("cancelled", "Scan cancelled")
            time.sleep(0.05)
        if self.beds:
            path = self.beds[DemoSource._next_bed % len(self.beds)]
            DemoSource._next_bed += 1
            return ScanImage(load_bed(path), DPI, meta={"demo": path.name})
        s = synth.random_scan(self.seed, dpi=self.dpi, background=self.background)
        self.seed += 1
        return ScanImage(s.image, s.dpi, meta={"demo_truth": len(s.truths)})
