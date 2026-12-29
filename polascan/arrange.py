"""Arrange the saved Polaroids into the order things happened, and export upload copies.

    <root>/order.json                    the order, plus a day and a note per Polaroid
    <root>/ordered/frames|photos/001_polaroid_0129.jpg ...   upload copies (JPEG q95, 4:4:4)
    <root>/ordered/order.csv             the same order as a table

Upload copies are all dated *on the export day*, one minute apart in this order. Google Photos sorts by the
EXIF date, so the Polaroids upload as one block, in sequence, apart from the phone photos of the same days.
The day each one was really taken (if set) and the note go into the image description.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import imageio
from .session import read_json

ORDER_FILE = "order.json"
OUT_DIR = "ordered"
KINDS = ("frames", "photos")
_NUM = re.compile(r"polaroid_(\d+)_frame\.tif$", re.I)
_EXPORTED = re.compile(r"^\d{3,}_polaroid_\d+\.jpg$", re.I)


@dataclass
class Item:
    polaroid: int
    day: str = ""  # ISO date the photo was taken, "" if unknown
    note: str = ""


def saved_polaroids(root: Path) -> list[int]:
    nums = []
    for f in (Path(root) / "frames").glob("polaroid_*_frame.tif"):
        m = _NUM.search(f.name)
        if m:
            nums.append(int(m.group(1)))
    return sorted(nums)


def _from_csv(path: Path, year: int) -> dict[int, Item]:
    """Seed from an earlier ordered/order.csv (seq, polaroid, estimated_moment 'Oct 12 16:43', event, ...)."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                n = int(row["polaroid"])
            except (KeyError, ValueError):
                continue
            day = ""
            moment = (row.get("estimated_moment") or row.get("day") or "").strip()
            for fmt in ("%b %d %H:%M", "%b %d", "%Y-%m-%d"):
                try:
                    d = dt.datetime.strptime(moment, fmt)
                    day = (d.replace(year=year) if d.year == 1900 else d).date().isoformat()
                    break
                except ValueError:
                    pass
            out[n] = Item(n, day, (row.get("event") or row.get("note") or "").strip())
    return out


def load(root: str | Path) -> list[Item]:
    """The saved order. Polaroids missing from it are appended in number order; deleted ones are dropped."""
    root = Path(root)
    have = saved_polaroids(root)
    known: list[Item] = []
    data = read_json(root / ORDER_FILE)
    if data is not None:
        known = [Item(int(d["polaroid"]), d.get("day", ""), d.get("note", "")) for d in data.get("items", [])]
    elif (root / OUT_DIR / "order.csv").exists():
        seeded = _from_csv(root / OUT_DIR / "order.csv", dt.date.today().year)
        with open(root / OUT_DIR / "order.csv", newline="", encoding="utf-8") as f:
            seq = [int(r["polaroid"]) for r in csv.DictReader(f) if r.get("polaroid", "").isdigit()]
        known = [seeded[n] for n in seq if n in seeded]
    present = set(have)
    items, seen = [], set()
    for it in known:
        if it.polaroid in present and it.polaroid not in seen:
            items.append(it)
            seen.add(it.polaroid)
    items += [Item(n) for n in have if n not in seen]
    return items


def save(root: str | Path, items: list[Item]) -> Path:
    p = Path(root) / ORDER_FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "items": [asdict(i) for i in items]}, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


def describe(item: Item, title: str = "") -> str:
    parts = [title] if title else []
    if item.day:
        parts.append(dt.date.fromisoformat(item.day).strftime("%a %b %d"))
    if item.note:
        parts.append(item.note)
    return " - ".join(parts)


def _exif(stamp: dt.datetime, description: str) -> Image.Exif:
    s = stamp.strftime("%Y:%m:%d %H:%M:%S")
    off = stamp.astimezone().strftime("%z")
    ex = Image.Exif()
    ex[0x0132] = s  # DateTime
    ex[0x010F] = "Polaroid"  # Make
    ex[0x0110] = "Polaroid (scan)"  # Model
    if description:
        ex[0x010E] = description  # ImageDescription
    sub = ex.get_ifd(0x8769)
    sub[0x9003] = s  # DateTimeOriginal
    sub[0x9004] = s  # DateTimeDigitized
    sub[0x9011] = f"{off[:3]}:{off[3:]}"  # OffsetTimeOriginal
    return ex


def export(root: str | Path, items: list[Item], kinds=("frames",), title: str = "",
           start: dt.datetime | None = None, step_s: int = 60, cancel=None, progress=None) -> Path:
    """Write the upload copies. Earlier copies in the same folders are replaced (they are only copies)."""
    root = Path(root)
    out = root / OUT_DIR
    start = start or dt.datetime.combine(dt.date.today(), dt.time(9, 0))
    for kind in kinds:
        d = out / kind
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            if _EXPORTED.match(old.name):
                old.unlink()
    rows = []
    total = len(items) * len(kinds)
    done = 0
    width = max(3, len(str(len(items))))
    for i, it in enumerate(items, 1):
        stamp = start + dt.timedelta(seconds=step_s * i)
        desc = describe(it, title)
        for kind in kinds:
            if cancel is not None and cancel.is_set():
                return out
            src = root / kind / f"polaroid_{it.polaroid:04d}_{kind[:-1]}.tif"
            arr, dpi = imageio.load_scan(src)
            dst = out / kind / f"{i:0{width}d}_polaroid_{it.polaroid:04d}.jpg"
            Image.fromarray(np.ascontiguousarray(imageio.to_uint8(arr))).save(
                dst, "JPEG", quality=95, subsampling=0, dpi=(dpi or 1200, dpi or 1200), exif=_exif(stamp, desc))
            ts = stamp.timestamp()
            os.utime(dst, (ts, ts))
            done += 1
            if progress:
                progress(f"Exporting {done} / {total}")
        rows.append([i, it.polaroid, it.day, it.note, stamp.strftime("%Y-%m-%d %H:%M:%S")])
    with open(out / "order.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "polaroid", "day", "note", "upload_date"])
        w.writerows(rows)
    return out
