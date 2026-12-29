"""What the app remembers: how to scan, and preferences such as the theme.

`ScanSettings` also travels with a session (in its session.json), so resuming one brings its settings back.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields, replace

from PySide6.QtCore import QObject, QSettings, Signal

from ..pipeline import Params

log = logging.getLogger(__name__)

SCANNER, FOLDER, DEMO = range(3)
FULL_BED_MM = (0.0, 0.0, 216.0, 297.0)
EXPORT_KINDS = (None, "png", "jpg")
THEMES = ("system", "light", "dark")

_LIMITS = {"mode": (0, 2), "dpi": (75, 9600), "expected": (0, 30), "inset": (0, 60), "threshold": (0, 1),
           "export": (0, 2)}


@dataclass(frozen=True)
class ScanSettings:
    mode: int = SCANNER
    device_id: str | None = None
    import_dir: str = ""
    dpi: int = 1200
    area_custom: bool = False
    region: list[float] = field(default_factory=lambda: list(FULL_BED_MM))  # x, y, width, height
    background: str = "light"  # "light" is the scanner's white lid, "dark" is black paper
    expected: int = 0  # Polaroids per scan, 0 = don't check
    inset: float = 6.0
    threshold: float = 0.7
    review_photo: bool = True
    dust: bool = True
    streaks: bool = True
    debug: bool = False
    export: int = 0  # index into EXPORT_KINDS

    @classmethod
    def from_dict(cls, data: dict) -> ScanSettings:
        """Settings from disk. Anything missing, damaged or out of range falls back to its default."""
        default, good = cls(), {}
        for f in fields(cls):
            if f.name not in data:
                continue
            fallback, value = getattr(default, f.name), data[f.name]
            try:
                if f.name == "region":
                    value = [max(0.0, float(v)) for v in value]
                    ok = len(value) == 4 and value[2] > 0 and value[3] > 0
                elif f.name == "device_id":
                    ok = value is None or isinstance(value, str)
                elif f.name == "background":
                    ok = value in ("light", "dark")
                else:
                    value = type(fallback)(value)
                    low, high = _LIMITS.get(f.name, (None, None))
                    ok = low is None or low <= value <= high
            except (TypeError, ValueError):
                ok = False
            if ok:
                good[f.name] = value
            else:
                log.warning("ignoring the saved setting %s=%r", f.name, data[f.name])
        return cls(**good)

    def to_dict(self) -> dict:
        return asdict(self)

    def params(self) -> Params:
        return Params(background=self.background, expected_count=self.expected, photo_inset_px=self.inset,
                      review_threshold=self.threshold, review_photo_fallback=self.review_photo,
                      remove_dust=self.dust, remove_streaks=self.streaks)


class Settings(QObject):
    """Every window reads from here and hears about changes through `changed`."""

    changed = Signal()
    theme_changed = Signal()

    def __init__(self, store: QSettings | None = None, parent=None):
        super().__init__(parent)
        self.store = store if store is not None else QSettings("PolaScan", "PolaScan")
        self.scan = self._load()

    def _load(self) -> ScanSettings:
        try:
            data = json.loads(self.store.value("ui") or "{}")
        except (TypeError, ValueError):
            log.warning("the saved settings can't be read, starting from the defaults")
            data = {}
        return ScanSettings.from_dict(data if isinstance(data, dict) else {})

    def update(self, **changes):
        self.replace(replace(self.scan, **changes))

    def replace(self, scan: ScanSettings):
        if scan != self.scan:
            self.scan = scan
            self.store.setValue("ui", json.dumps(scan.to_dict()))
            self.changed.emit()

    def reset(self):
        """Back to the defaults, except for which scanner and folder are used."""
        self.replace(ScanSettings(mode=self.scan.mode, device_id=self.scan.device_id,
                                  import_dir=self.scan.import_dir))
        self.sounds = self.show_dust = True
        self.theme = "system"

    # ------------------------------------------------------------------ preferences

    @property
    def theme(self) -> str:
        value = self.store.value("theme", "system")
        return value if value in THEMES else "system"

    @theme.setter
    def theme(self, value: str):
        if value != self.theme:
            self.store.setValue("theme", value)
            self.theme_changed.emit()

    def _flag(self, key: str) -> bool:
        return str(self.store.value(key, "true")).lower() == "true"  # QSettings gives back text on some systems

    @property
    def sounds(self) -> bool:
        return self._flag("sounds")

    @sounds.setter
    def sounds(self, on: bool):
        if on != self.sounds:
            self.store.setValue("sounds", on)
            self.changed.emit()

    @property
    def show_dust(self) -> bool:
        return self._flag("show_dust")

    @show_dust.setter
    def show_dust(self, on: bool):
        if on != self.show_dust:
            self.store.setValue("show_dust", on)
            self.changed.emit()

    @property
    def last_folder(self) -> str:
        return str(self.store.value("last_folder") or "")

    @last_folder.setter
    def last_folder(self, path: str):
        self.store.setValue("last_folder", str(path))

    # ------------------------------------------------------------------ how long a scan takes

    def _duration_key(self) -> str:
        return f"scan_s/{self.scan.mode}/{self.scan.dpi}/{int(self.scan.area_custom)}"

    def scan_seconds(self) -> float | None:
        """How long the last scan with these settings took, for the time left."""
        try:
            return float(self.store.value(self._duration_key())) or None
        except (TypeError, ValueError):
            return None

    def remember_scan_seconds(self, seconds: float):
        self.store.setValue(self._duration_key(), float(seconds))
