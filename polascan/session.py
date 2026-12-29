"""Output session: folder layout, resumable numbering, CSV log. Never overwrites.

    <root>/frames/polaroid_0001_frame.tif
    <root>/photos/polaroid_0001_photo.tif
    <root>/raw_scans/scan_001.tif   (+ scan_001.json with the geometry of every crop)
    <root>/exports/...              (optional PNG/JPEG sharing copies)
    <root>/log.csv
    <root>/session.json
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import dust, imageio
from .pipeline import Detection, ScanResult

log = logging.getLogger(__name__)

CSV_FIELDS = ["polaroid", "frame_file", "photo_file", "scan", "scan_file", "index_in_scan",
              "centre_x_mm", "centre_y_mm", "rotation_deg", "format", "confidence", "flags",
              "reviewed", "frame_w_px", "frame_h_px", "photo_w_px", "photo_h_px", "timestamp"]


@dataclass
class SessionStats:
    scans: int = 0
    saved: int = 0
    flagged: int = 0
    reviewed: int = 0
    skipped: int = 0


@dataclass
class SessionState:
    created: str = ""
    next_polaroid: int = 1
    next_scan: int = 1
    settings: dict = field(default_factory=dict)
    imported_files: list[str] = field(default_factory=list)
    totals: dict = field(default_factory=dict)


def read_json(path: Path) -> dict | None:
    """The object in a JSON file, or None if there isn't one. A damaged file is set aside, not overwritten."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except FileNotFoundError:
        return None
    except ValueError:
        pass
    aside = path.with_name(f"{path.name}.{dt.datetime.now():%Y%m%d-%H%M%S}.damaged")
    path.replace(aside)
    log.warning("%s was damaged; kept as %s", path, aside.name)
    return None


class Session:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.frames = self.root / "frames"
        self.photos = self.root / "photos"
        self.raw = self.root / "raw_scans"
        self.exports = self.root / "exports"
        self.debug = self.root / "debug"
        for d in (self.frames, self.photos, self.raw):
            d.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "session.json"
        self.log_path = self.root / "log.csv"
        self._lock = threading.Lock()
        self.stats = SessionStats()  # this run only
        data = read_json(self.state_path)
        if data is not None:
            self.state = SessionState(**{k: v for k, v in data.items() if k in SessionState.__dataclass_fields__})
            self.resumed = True
        else:
            self.state = SessionState(created=dt.datetime.now().isoformat(timespec="seconds"))
            self.resumed = False
        self._sync_counters_with_disk()
        self._save_state()

    # ------------------------------------------------------------------ numbering

    def _max_on_disk(self, folder: Path, pattern: str) -> int:
        rx = re.compile(pattern)
        best = 0
        for p in folder.glob("*"):
            m = rx.match(p.name)
            if m:
                best = max(best, int(m.group(1)))
        return best

    def _sync_counters_with_disk(self):
        """Counters never go below what's already on disk (robust to a lost session.json)."""
        mp = max(self._max_on_disk(self.frames, r"polaroid_(\d+)_frame\."),
                 self._max_on_disk(self.photos, r"polaroid_(\d+)_photo\."))
        ms = self._max_on_disk(self.raw, r"scan_(\d+)\.")
        if self.log_path.exists():
            try:
                with open(self.log_path, newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        ms = max(ms, int(row.get("scan") or 0))
                        mp = max(mp, int(row.get("polaroid") or 0))
            except (ValueError, csv.Error):
                pass
        self.state.next_polaroid = max(self.state.next_polaroid, mp + 1)
        self.state.next_scan = max(self.state.next_scan, ms + 1)

    def _save_state(self):
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def update_settings(self, settings: dict):
        with self._lock:
            self.state.settings = settings
            self._save_state()

    def _claim_polaroid(self) -> int:
        while True:
            n = self.state.next_polaroid
            self.state.next_polaroid += 1
            if not (self.frames / f"polaroid_{n:04d}_frame.tif").exists() and \
                    not (self.photos / f"polaroid_{n:04d}_photo.tif").exists():
                return n

    def claim_scan_number(self) -> int:
        with self._lock:
            while True:
                n = self.state.next_scan
                self.state.next_scan += 1
                if not any(self.raw.glob(f"scan_{n:03d}.*")):
                    self._save_state()
                    return n

    # ------------------------------------------------------------------ saving

    def save_crops(self, scan_no: int, result: ScanResult, export: str | None = None,
                   raw_name: str = "") -> list[dict]:
        """Write FRAME/PHOTO TIFFs (+ optional copies) and log rows. Returns the rows.

        All or nothing: if a file can't be written (a full disk, say), the ones already written by this call are
        removed, so saving again doesn't leave doubles."""
        kept = [d for d in result.detections if d.keep]
        written: list[Path] = []
        try:
            rows = [self._save_crop(i, det, result.dpi, scan_no, raw_name, export, written)
                    for i, det in enumerate(kept, 1)]
            self._append_log(rows)
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        for det, row in zip(kept, rows):
            det.metrics["polaroid"] = row["polaroid"]
        flagged = sum(1 for d in kept if d.flags)
        self.stats.saved += len(rows)
        self.stats.flagged += flagged
        self.stats.reviewed += sum(1 for d in kept if d.metrics.get("reviewed"))
        self.stats.skipped += len(result.detections) - len(kept)
        with self._lock:
            t = self.state.totals
            t["saved"] = t.get("saved", 0) + len(rows)
            t["flagged"] = t.get("flagged", 0) + flagged
            self._save_state()
        return rows

    def _save_crop(self, i: int, det: Detection, dpi: float, scan_no: int, raw_name: str, export: str | None,
                   written: list[Path]) -> dict:
        """Write one Polaroid's files, adding each to `written`, and return its log row."""
        with self._lock:
            n = self._claim_polaroid()
            self._save_state()
        name = f"polaroid_{n:04d}"
        frame, photo = f"{name}_frame", f"{name}_photo"
        original = self.root / "original"
        written.append(imageio.save_tiff(self.frames / f"{frame}.tif", det.frame_img, dpi))
        written.append(imageio.save_tiff(self.photos / f"{photo}.tif", det.photo_img, dpi))
        if det.dust_undo:  # dust was filled: keep the crops as they were too
            written.append(imageio.save_tiff(original / "frames" / f"{frame}.tif",
                                             dust.restore(det.frame_img, det.dust_undo["frame"]), dpi))
            written.append(imageio.save_tiff(original / "photos" / f"{photo}.tif",
                                             dust.restore(det.photo_img, det.dust_undo["photo"]), dpi))
        if export in ("png", "jpg"):
            written.append(imageio.save_export_copy(self.exports / "frames" / f"{frame}.{export}",
                                                    det.frame_img, dpi, export))
            written.append(imageio.save_export_copy(self.exports / "photos" / f"{photo}.{export}",
                                                    det.photo_img, dpi, export))
        c = det.frame_quad.mean(0) / dpi * 25.4
        return {
            "polaroid": n, "frame_file": f"frames/{frame}.tif", "photo_file": f"photos/{photo}.tif",
            "scan": scan_no, "scan_file": raw_name, "index_in_scan": i,
            "centre_x_mm": round(float(c[0]), 1), "centre_y_mm": round(float(c[1]), 1),
            "rotation_deg": round(det.rotation_deg, 2), "format": det.format_key or "unknown",
            "confidence": round(det.confidence, 3), "flags": ";".join(det.flags),
            "reviewed": "yes" if det.metrics.get("reviewed") else "",
            "frame_w_px": det.frame_img.shape[1], "frame_h_px": det.frame_img.shape[0],
            "photo_w_px": det.photo_img.shape[1], "photo_h_px": det.photo_img.shape[0],
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        }

    def _append_log(self, rows: list[dict]):
        with self._lock:
            new = not self.log_path.exists()
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                if new:
                    w.writeheader()
                w.writerows(rows)

    def raw_path(self, scan_no: int, ext: str = ".tif") -> Path:
        return self.raw / f"scan_{scan_no:03d}{ext}"

    def save_raw(self, scan_no: int, image: np.ndarray | None, dpi: float, source_file: Path | None = None) -> Path:
        """Untouched full-bed scan: byte copy of an imported file, else lossless TIFF."""
        if source_file is not None:
            return imageio.copy_file(source_file, self.raw_path(scan_no, Path(source_file).suffix.lower()))
        return imageio.save_tiff(self.raw_path(scan_no), image, dpi, level=4)

    def save_geometry(self, scan_no: int, result: ScanResult, raw_name: str, extra: dict | None = None):
        data = {
            "scan": scan_no, "raw_file": raw_name, "dpi": result.dpi, "scan_flags": result.flags,
            "background_rgb": result.background.colour.round(1).tolist() if result.background else None,
            "polaroids": [dict(d.to_json(result.dpi), polaroid=d.metrics.get("polaroid"))
                          for d in result.detections if d.keep],
            "rejected": [d.to_json(result.dpi) for d in result.detections if not d.keep],
            "streaks": [s.to_json() for s in result.streaks],
            **(extra or {}),
        }
        p = self.raw / f"scan_{scan_no:03d}.json"
        if p.exists():
            p = self.raw / f"scan_{scan_no:03d}.{dt.datetime.now():%H%M%S}.json"
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def mark_imported(self, path: Path):
        with self._lock:
            self.state.imported_files.append(str(Path(path).resolve()))
            self._save_state()

    def finish_scan(self):
        with self._lock:
            self.stats.scans += 1
            self.state.totals["scans"] = self.state.totals.get("scans", 0) + 1
            self._save_state()

    def summary(self) -> str:
        s, t = self.stats, self.state.totals
        return (f"This run: {s.scans} scans, {s.saved} Polaroids saved "
                f"({s.flagged} flagged, {s.reviewed} reviewed/edited, {s.skipped} discarded).\n"
                f"Session total: {t.get('scans', 0)} scans, {t.get('saved', 0)} Polaroids, "
                f"{t.get('flagged', 0)} flagged.\nFolder: {self.root}")
