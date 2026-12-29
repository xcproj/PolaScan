"""Direct flatbed scanning through Windows Image Acquisition (WIA 2.0 automation).

Rules enforced here:
  * resolution must be one the driver offers AND not above its optical
    resolution (if the driver reports it) - never interpolated
  * highest offered colour bit depth (48-bit if available)
  * brightness/contrast at the driver's neutral default
  * lossless transfer only (TIFF > PNG > BMP), never JPEG
All COM work happens on the calling (worker) thread.
"""

from __future__ import annotations

import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..imageio import load_scan
from .base import ScanImage, ScannerError, ScanSource

WIA_DEVICE_TYPE_SCANNER = 1
DPS_HORIZONTAL_BED_SIZE, DPS_VERTICAL_BED_SIZE = 3074, 3075  # 1/1000 inch
DPS_OPTICAL_XRES, DPS_OPTICAL_YRES = 3090, 3091
IPA_ITEM_NAME = 4098
IPA_DATATYPE, IPA_DEPTH = 4103, 4104
IPS_CUR_INTENT, IPS_XRES, IPS_YRES = 6146, 6147, 6148
IPS_XPOS, IPS_YPOS, IPS_XEXTENT, IPS_YEXTENT = 6149, 6150, 6151, 6152
IPS_BRIGHTNESS, IPS_CONTRAST = 6154, 6155
WIA_DATA_COLOR = 3
WIA_INTENT_IMAGE_TYPE_COLOR = 1
FORMAT_IDS = {
    "TIFF": "{B96B3CB1-0728-11D3-9D7B-0000F81EF32E}",
    "PNG": "{B96B3CAF-0728-11D3-9D7B-0000F81EF32E}",
    "BMP": "{B96B3CAB-0728-11D3-9D7B-0000F81EF32E}",
}
EXT = {"TIFF": ".tif", "PNG": ".png", "BMP": ".bmp"}

WIA_ERRORS = {
    0x80210001: ("other", "The scanner reported a general error."),
    0x80210005: ("offline", "The scanner is offline. Check that it is switched on and the USB cable is connected."),
    0x80210006: ("busy", "The scanner is busy (maybe printing, or another app is using it)."),
    0x80210007: ("warming_up", "The scanner is warming up."),
    0x80210008: ("other", "The scanner needs attention (check its display)."),
    0x8021000A: ("offline", "Lost communication with the scanner. Check the USB cable and that it isn't asleep."),
    0x8021000C: ("other", "The scanner rejected the settings."),
    0x8021000D: ("busy", "The scanner is locked by another application."),
    0x8021000E: ("other", "The scanner driver crashed. Unplug/replug the USB cable and retry."),
    0x80210015: ("not_found", "No scanner is available. Is it connected by USB and switched on?"),
    0x80210016: ("cover_open", "The scanner lid is open."),
    0x80210017: ("other", "The scanner lamp is off."),
    0x80210064: ("cancelled", "Scan cancelled."),
}


def _com():
    import pythoncom
    import win32com.client
    return pythoncom, win32com.client


def _code(e) -> int:
    try:
        sc = e.excepinfo[5] if e.excepinfo else None
    except Exception:
        sc = None
    code = sc if sc else getattr(e, "hresult", 0)
    return int(code) & 0xFFFFFFFF


def translate(e) -> ScannerError:
    kind, msg = WIA_ERRORS.get(_code(e), ("other", f"Scanner error: {e}"))
    return ScannerError(kind, msg)


def _prop(props, pid):
    for i in range(1, props.Count + 1):
        p = props.Item(i)
        if p.PropertyID == pid:
            return p
    return None


def _valid(p):
    if p is None:
        return []
    if p.SubType == 1:
        return list(range(p.SubTypeMin, p.SubTypeMax + 1, max(1, p.SubTypeStep)))
    if p.SubType in (2, 3):
        return [p.SubTypeValues.Item(i) for i in range(1, p.SubTypeValues.Count + 1)]
    return [p.Value]


def _set(props, pid, value):
    p = _prop(props, pid)
    if p is None or p.IsReadOnly:
        return False
    p.Value = value
    return True


@dataclass
class WiaDevice:
    device_id: str
    name: str
    port: str

    @property
    def is_usb(self) -> bool:
        return "usb" in self.port.lower()


def list_devices() -> list[WiaDevice]:
    pythoncom, client = _com()
    pythoncom.CoInitialize()
    try:
        dm = client.Dispatch("WIA.DeviceManager")
        out = []
        for i in range(1, dm.DeviceInfos.Count + 1):
            info = dm.DeviceInfos.Item(i)
            escl = "escl" in str(info.DeviceID).lower()  # Windows' driverless entry for the same scanner
            if info.Type != WIA_DEVICE_TYPE_SCANNER and not escl:
                continue
            props = {info.Properties.Item(j).Name: info.Properties.Item(j).Value
                     for j in range(1, info.Properties.Count + 1)}
            name = str(props.get("Name", "Scanner")) + (" (driverless)" if escl else "")
            out.append(WiaDevice(info.DeviceID, name, str(props.get("Port", ""))))
        # prefer USB, then the maker's driver over the driverless entry of the same scanner
        out.sort(key=lambda d: (not d.is_usb, "driverless" in d.name))
        return out
    finally:
        pythoncom.CoUninitialize()


class WiaSource(ScanSource):
    name = "Scanner (WIA)"

    def __init__(self, device_id: str | None = None, dpi: int = 1200, region_mm=None, retries: int = 3,
                 extra_props: dict[int, int] | None = None):
        self.device_id = device_id
        self.dpi = dpi
        self.region_mm = region_mm  # (x, y, w, h) or None for the full bed
        self.retries = retries
        self.extra_props = dict(extra_props or {})  # driver-private settings {property id: value}
        self.last_settings: dict = {}

    def describe(self) -> str:
        return f"WIA scanner {self.device_id or '(first found)'} @ {self.dpi} dpi"

    def _connect(self, client):
        dm = client.Dispatch("WIA.DeviceManager")
        infos = [dm.DeviceInfos.Item(i) for i in range(1, dm.DeviceInfos.Count + 1)]
        # an explicitly chosen device is used whatever its type (the eSCL/driverless entry reports 65535)
        infos = [d for d in infos if d.Type == WIA_DEVICE_TYPE_SCANNER or d.DeviceID == self.device_id]
        if not infos:
            raise ScannerError("not_found", "No scanner found. Is it plugged in by USB, switched on and awake?")
        info = next((d for d in infos if d.DeviceID == self.device_id), None) if self.device_id else infos[0]
        if info is None:
            raise ScannerError("not_found", "The selected scanner is not connected (it may be asleep or unplugged).")
        return info.Connect()

    def _configure(self, device):
        items = [device.Items.Item(i) for i in range(1, device.Items.Count + 1)]
        item = items[0]
        for it in items:  # prefer the flatbed item
            p = _prop(it.Properties, IPA_ITEM_NAME)
            if p is not None and "flatbed" in str(p.Value).lower():
                item = it
        props, dprops = item.Properties, device.Properties

        _set(props, IPS_CUR_INTENT, WIA_INTENT_IMAGE_TYPE_COLOR)
        _set(props, IPA_DATATYPE, WIA_DATA_COLOR)
        depths = [d for d in _valid(_prop(props, IPA_DEPTH)) if d in (24, 48)]
        if depths:
            _set(props, IPA_DEPTH, max(depths))

        res_ok = _valid(_prop(props, IPS_XRES))
        optical = _prop(dprops, DPS_OPTICAL_XRES)
        if res_ok and self.dpi not in res_ok:
            raise ScannerError("unsupported", f"The scanner does not offer {self.dpi} dpi (offers {res_ok}).")
        if optical is not None and optical.Value and self.dpi > int(optical.Value):
            raise ScannerError("unsupported", f"{self.dpi} dpi is above the optical resolution ({optical.Value} dpi).")
        _set(props, IPS_XRES, self.dpi)
        _set(props, IPS_YRES, self.dpi)
        for pid in (IPS_BRIGHTNESS, IPS_CONTRAST):  # neutral
            p = _prop(props, pid)
            if p is not None and not p.IsReadOnly:
                p.Value = p.SubTypeDefault if p.SubType else 0

        xe, ye = _prop(props, IPS_XEXTENT), _prop(props, IPS_YEXTENT)
        bw, bh = _prop(dprops, DPS_HORIZONTAL_BED_SIZE), _prop(dprops, DPS_VERTICAL_BED_SIZE)
        max_w = xe.SubTypeMax if (xe is not None and xe.SubType == 1) else round(bw.Value * self.dpi / 1000)
        max_h = ye.SubTypeMax if (ye is not None and ye.SubType == 1) else round(bh.Value * self.dpi / 1000)
        if self.region_mm:
            x, y, w, h = (round(v / 25.4 * self.dpi) for v in self.region_mm)
            x, y = max(0, min(x, max_w - 1)), max(0, min(y, max_h - 1))
            w, h = max(1, min(w, max_w - x)), max(1, min(h, max_h - y))
        else:
            x, y, w, h = 0, 0, max_w, max_h
        for pid, val in self.extra_props.items():  # device or item property, whichever has it
            if not (_set(dprops, pid, val) or _set(props, pid, val)):
                raise ScannerError("unsupported", f"The scanner has no writable property {pid}.")
        _set(props, IPS_XPOS, x)
        _set(props, IPS_YPOS, y)
        _set(props, IPS_XEXTENT, w)
        _set(props, IPS_YEXTENT, h)

        fmts = [item.Formats.Item(i).upper() for i in range(1, item.Formats.Count + 1)]
        fmt = next((f for f in ("TIFF", "PNG", "BMP") if FORMAT_IDS[f] in fmts), None)
        if fmt is None:
            raise ScannerError("unsupported", "The scanner offers no lossless transfer format.")
        self.last_settings = {"dpi": self.dpi, "depth": max(depths) if depths else None, "format": fmt,
                              "region_px": [x, y, w, h], "optical_dpi": optical.Value if optical else None,
                              "extra_props": dict(self.extra_props)}
        return item, fmt

    def scan(self, cancel: threading.Event, progress=lambda msg: None) -> ScanImage:
        try:
            pythoncom, client = _com()
            import pywintypes
        except ImportError:
            raise ScannerError("unsupported", "Scanning from here needs Windows. Use Folder instead, with any "
                                              "scanning app.") from None
        pythoncom.CoInitialize()
        try:
            attempt = 0
            while True:
                attempt += 1
                try:
                    progress("Connecting to scanner ...")
                    device = self._connect(client)
                    item, fmt = self._configure(device)
                    progress(f"Scanning at {self.dpi} dpi ({self.last_settings.get('depth')}-bit) - "
                             "a full bed takes a few minutes ...")
                    t0 = time.perf_counter()
                    image_file = item.Transfer(FORMAT_IDS[fmt])
                    elapsed = time.perf_counter() - t0
                    with tempfile.TemporaryDirectory(prefix="polascan_") as td:
                        path = Path(td) / f"scan{EXT[fmt]}"
                        image_file.SaveFile(str(path))
                        del image_file
                        progress("Reading scan ...")
                        img, _ = load_scan(path)
                    return ScanImage(img, float(self.dpi), meta={**self.last_settings, "scan_s": round(elapsed, 1)})
                except pywintypes.com_error as e:
                    err = translate(e)
                    if err.kind in ("busy", "warming_up") and attempt <= self.retries and not cancel.is_set():
                        progress(f"{err} Retrying in 5 s ...")
                        time.sleep(5)
                        continue
                    raise err from None
        finally:
            pythoncom.CoUninitialize()
