"""Image loading/saving. Lossless, bit-depth preserving, never overwrites."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

SCAN_EXTENSIONS = {".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}


def _normalize_channels(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.ascontiguousarray(np.repeat(arr[:, :, None], 3, axis=2))
    if arr.shape[2] == 4:
        return np.ascontiguousarray(arr[:, :, :3])
    return arr


def _tiff_dpi(tif: tifffile.TiffFile) -> float | None:
    tags = tif.pages[0].tags
    if "XResolution" not in tags:
        return None
    num, den = tags["XResolution"].value
    if not den or not num:
        return None
    res = num / den
    unit = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else 2
    if int(unit) == 3:  # centimetre
        res *= 2.54
    elif int(unit) == 1:  # no unit -> meaningless
        return None
    return float(res)


def load_scan(path: str | Path) -> tuple[np.ndarray, float | None]:
    """Load a scan as an RGB uint8/uint16 array plus its dpi (None if unknown)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tif:
            arr = tif.pages[0].asarray()
            dpi = _tiff_dpi(tif)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)  # planar -> interleaved
        return _normalize_channels(arr), dpi

    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise IOError(f"could not read image: {path}")
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB if arr.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    dpi = None
    try:
        with Image.open(path) as im:
            d = im.info.get("dpi")
            if d and d[0] and d[0] > 1:
                dpi = float(d[0])
    except Exception:
        pass
    return _normalize_channels(arr), dpi


def _claim(path: Path) -> Path:
    """Temp path in the same folder; caller renames it to `path` (fails if it exists)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    return path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.part")


def _commit(tmp: Path, path: Path) -> None:
    try:
        if path.exists():
            raise FileExistsError(path)
        os.rename(tmp, path)  # on Windows this refuses to overwrite
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_tiff(path: str | Path, arr: np.ndarray, dpi: float, level: int = 6) -> Path:
    """Lossless deflate TIFF (with predictor), keeps dtype, embeds dpi. Never overwrites."""
    path = Path(path)
    tmp = _claim(path)
    try:
        tifffile.imwrite(
            tmp, arr,
            photometric="rgb" if arr.ndim == 3 else "minisblack",
            compression="zlib", compressionargs={"level": level}, predictor=True,
            rowsperstrip=64, maxworkers=os.cpu_count() or 4,
            resolution=(dpi, dpi), resolutionunit="INCH",
            metadata=None,
        )
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _commit(tmp, path)
    return path


def copy_file(src: str | Path, dst: str | Path) -> Path:
    """Byte-for-byte copy, never overwrites."""
    dst = Path(dst)
    tmp = _claim(dst)
    shutil.copyfile(src, tmp)
    _commit(tmp, dst)
    return dst


def to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return ((arr.astype(np.uint32) + 128) // 257).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def save_export_copy(path: str | Path, arr: np.ndarray, dpi: float, kind: str) -> Path:
    """Sharing copy: 'png' (keeps 16-bit) or 'jpg' (8-bit, q=95, 4:4:4)."""
    path = Path(path)
    tmp = _claim(path)
    try:
        if kind == "jpg":
            Image.fromarray(to_uint8(arr)).save(tmp, "JPEG", quality=95, subsampling=0,
                                                dpi=(dpi, dpi))
        elif kind == "png":
            if arr.dtype == np.uint16:
                ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise IOError("png encode failed")
                tmp.write_bytes(buf.tobytes())
            else:
                Image.fromarray(arr).save(tmp, "PNG", dpi=(dpi, dpi))
        else:
            raise ValueError(kind)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _commit(tmp, path)
    return path


def downscale(arr: np.ndarray, max_side: int) -> np.ndarray:
    """Area-downscaled uint8 copy whose longest side is at most max_side."""
    h, w = arr.shape[:2]
    s = max(h, w) / max_side
    if s <= 1:
        return to_uint8(arr).copy()
    small = cv2.resize(arr, (max(1, round(w / s)), max(1, round(h / s))), interpolation=cv2.INTER_AREA)
    return to_uint8(small)
