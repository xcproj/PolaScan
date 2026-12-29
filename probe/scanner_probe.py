"""Milestone 1 - WIA scanner probe.

Lists WIA scanners, connects to the first one,
dumps every device/item property with its valid values, then does one
1200 dpi colour full-bed test scan and saves it as a lossless TIFF.

Usage:
    python probe/scanner_probe.py              # list + dump + test scan
    python probe/scanner_probe.py --no-scan    # list + dump only
    python probe/scanner_probe.py --dpi 600    # test scan at another dpi
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pythoncom
import tifffile
import win32com.client
from PIL import Image

# WIA constants
WIA_DEVICE_TYPE_SCANNER = 1
WIA_SUBTYPE = {0: "unspecified", 1: "range", 2: "list", 3: "flag"}

# Device properties (WIA_DPS_*)
DPS_HORIZONTAL_BED_SIZE = 3074  # thousandths of an inch
DPS_VERTICAL_BED_SIZE = 3075
DPS_OPTICAL_XRES = 3090
DPS_OPTICAL_YRES = 3091

# Item properties (WIA_IPA_* / WIA_IPS_*)
IPA_DATATYPE = 4103
IPA_DEPTH = 4104
IPA_COMPRESSION = 4107
IPA_CHANNELS_PER_PIXEL = 4109
IPA_BITS_PER_CHANNEL = 4110
IPS_CUR_INTENT = 6146
IPS_XRES = 6147
IPS_YRES = 6148
IPS_XPOS = 6149
IPS_YPOS = 6150
IPS_XEXTENT = 6151
IPS_YEXTENT = 6152
IPS_BRIGHTNESS = 6154
IPS_CONTRAST = 6155

WIA_DATA_COLOR = 3
WIA_INTENT_IMAGE_TYPE_COLOR = 0x1
WIA_COMPRESSION_NONE = 0

FORMATS = {
    "{B96B3CB1-0728-11D3-9D7B-0000F81EF32E}": "TIFF",
    "{B96B3CAB-0728-11D3-9D7B-0000F81EF32E}": "BMP",
    "{B96B3CAF-0728-11D3-9D7B-0000F81EF32E}": "PNG",
    "{B96B3CAE-0728-11D3-9D7B-0000F81EF32E}": "JPEG",
    "{B96B3CAA-0728-11D3-9D7B-0000F81EF32E}": "MEMORYBMP",
    "{B96B3CA9-0728-11D3-9D7B-0000F81EF32E}": "RAWRGB",
}
FORMAT_ID = {v: k for k, v in FORMATS.items()}
# Preferred transfer formats, lossless only, in order.
LOSSLESS_PREFERENCE = ["TIFF", "PNG", "BMP"]

KEY_PROPS = {
    "Resolution (X)": IPS_XRES,
    "Resolution (Y)": IPS_YRES,
    "Current intent (colour mode)": IPS_CUR_INTENT,
    "Data type": IPA_DATATYPE,
    "Bit depth (bits per pixel)": IPA_DEPTH,
    "Bits per channel": IPA_BITS_PER_CHANNEL,
    "Channels per pixel": IPA_CHANNELS_PER_PIXEL,
    "Brightness": IPS_BRIGHTNESS,
    "Contrast": IPS_CONTRAST,
    "Compression": IPA_COMPRESSION,
}


def find_prop(props, prop_id):
    for p in props:
        if p.PropertyID == prop_id:
            return p
    return None


def describe_valid(p):
    try:
        sub = p.SubType
    except Exception:
        return ""
    if sub == 1:
        return f"range {p.SubTypeMin}..{p.SubTypeMax} step {p.SubTypeStep} (default {p.SubTypeDefault})"
    if sub in (2, 3):
        vals = [p.SubTypeValues.Item(i) for i in range(1, p.SubTypeValues.Count + 1)]
        return f"{WIA_SUBTYPE[sub]} {vals} (default {p.SubTypeDefault})"
    return ""


def dump_props(title, props):
    print(f"\n=== {title} ===")
    for p in props:
        try:
            value = p.Value
        except Exception as e:  # some props are write-only / unreadable
            value = f"<unreadable: {e}>"
        ro = "RO" if p.IsReadOnly else "RW"
        valid = describe_valid(p)
        print(f"  [{p.PropertyID:5d}] {ro} {p.Name:<40} = {value!s:<14} {valid}")


def valid_values(p):
    if p is None:
        return []
    if p.SubType == 1:
        return list(range(p.SubTypeMin, p.SubTypeMax + 1, max(p.SubTypeStep, 1)))
    if p.SubType in (2, 3):
        return [p.SubTypeValues.Item(i) for i in range(1, p.SubTypeValues.Count + 1)]
    return [p.Value]


def set_prop(props, prop_id, value, label):
    p = find_prop(props, prop_id)
    if p is None:
        print(f"  (no {label} property, skipped)")
        return False
    if p.IsReadOnly:
        print(f"  ({label} is read-only = {p.Value}, skipped)")
        return False
    try:
        p.Value = value
        print(f"  set {label} = {value}")
        return True
    except Exception as e:
        print(f"  !! could not set {label} = {value}: {e}")
        return False


def list_scanners(dm):
    scanners = []
    print("=== WIA devices ===")
    for i in range(1, dm.DeviceInfos.Count + 1):
        info = dm.DeviceInfos.Item(i)
        name = info.Properties("Name").Value
        kind = "scanner" if info.Type == WIA_DEVICE_TYPE_SCANNER else f"type {info.Type}"
        print(f"  {i}. {name} ({kind})  id={info.DeviceID}")
        if info.Type == WIA_DEVICE_TYPE_SCANNER:
            scanners.append(info)
    return scanners


def pick_scanner(scanners):
    return scanners[0]


def transfer_formats(item):
    fmts = []
    for i in range(1, item.Formats.Count + 1):
        fid = item.Formats.Item(i)
        fmts.append(FORMATS.get(fid.upper(), fid))
    return fmts


def load_scan(path):
    """Load a WIA transfer file into a numpy array, keeping bit depth."""
    if path.suffix.lower() in (".tif", ".tiff"):
        return tifffile.imread(path)
    import cv2  # handles 16-bit PNG; BMP up to 32-bit
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is not None:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if arr.ndim == 3 else arr
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def test_scan(device, dpi, out_dir):
    item = device.Items.Item(1)
    props = item.Properties
    dprops = device.Properties

    print(f"\n=== Test scan: {dpi} dpi colour, full bed ===")
    set_prop(props, IPS_CUR_INTENT, WIA_INTENT_IMAGE_TYPE_COLOR, "intent")
    set_prop(props, IPA_DATATYPE, WIA_DATA_COLOR, "data type")
    depth_p = find_prop(props, IPA_DEPTH)
    depths = valid_values(depth_p)
    if depths:
        set_prop(props, IPA_DEPTH, max(depths), "bit depth")
    set_prop(props, IPS_XRES, dpi, "x resolution")
    set_prop(props, IPS_YRES, dpi, "y resolution")
    # Neutral brightness/contrast: use the driver default (usually 0).
    for pid, label in ((IPS_BRIGHTNESS, "brightness"), (IPS_CONTRAST, "contrast")):
        p = find_prop(props, pid)
        if p is not None and not p.IsReadOnly:
            set_prop(props, pid, p.SubTypeDefault if p.SubType else 0, label)
    set_prop(props, IPS_XPOS, 0, "x pos")
    set_prop(props, IPS_YPOS, 0, "y pos")

    # Full bed: max extent valid at the chosen resolution (fallback: bed size).
    bed_w = find_prop(dprops, DPS_HORIZONTAL_BED_SIZE)
    bed_h = find_prop(dprops, DPS_VERTICAL_BED_SIZE)
    xe = find_prop(props, IPS_XEXTENT)
    ye = find_prop(props, IPS_YEXTENT)
    want_w = xe.SubTypeMax if xe is not None and xe.SubType == 1 else round(bed_w.Value * dpi / 1000)
    want_h = ye.SubTypeMax if ye is not None and ye.SubType == 1 else round(bed_h.Value * dpi / 1000)
    set_prop(props, IPS_XEXTENT, want_w, "x extent")
    set_prop(props, IPS_YEXTENT, want_h, "y extent")

    actual = {k: find_prop(props, pid).Value for k, pid in KEY_PROPS.items() if find_prop(props, pid)}
    print("  effective settings:", actual)

    fmts = transfer_formats(item)
    fmt = next((f for f in LOSSLESS_PREFERENCE if f in fmts), None)
    if fmt is None:
        print(f"  !! no lossless transfer format offered (offered: {fmts}); aborting test scan")
        return
    print(f"  transfer format: {fmt} (offered: {fmts})")

    out_dir.mkdir(parents=True, exist_ok=True)
    native = out_dir / f"probe_native_{dpi}dpi.{fmt.lower() if fmt != 'TIFF' else 'tif'}"
    if native.exists():
        native.unlink()

    print("  scanning... (a full-bed 1200 dpi scan can take several minutes)")
    t0 = time.perf_counter()
    image_file = item.Transfer(FORMAT_ID[fmt])
    scan_s = time.perf_counter() - t0
    image_file.SaveFile(str(native))
    print(f"  scan + transfer time: {scan_s:.1f} s")
    print(f"  WIA ImageFile: {image_file.Width} x {image_file.Height} px, "
          f"{image_file.PixelDepth} bpp, h-res {image_file.HorizontalResolution}, "
          f"v-res {image_file.VerticalResolution}")

    print(f"  native file: {native}  ({native.stat().st_size / 1e6:.1f} MB)")
    try:
        arr = load_scan(native)
    except Exception as e:  # e.g. a 48-bit BMP that Pillow can't read - the native file is still kept
        print(f"  !! could not decode the native file for TIFF conversion: {e}")
        return
    tif = out_dir / f"probe_scan_{dpi}dpi.tif"
    if tif.exists():
        tif.unlink()
    tifffile.imwrite(tif, arr, photometric="rgb" if arr.ndim == 3 else "minisblack",
                     compression="deflate", resolution=(dpi, dpi), resolutionunit="INCH")
    print(f"  array: {arr.shape[1]} x {arr.shape[0]} px, dtype {arr.dtype}, "
          f"{arr.shape[2] if arr.ndim == 3 else 1} channels")
    print(f"  physical size: {arr.shape[1] / dpi * 25.4:.1f} x {arr.shape[0] / dpi * 25.4:.1f} mm")
    print(f"  lossless TIFF: {tif}  ({tif.stat().st_size / 1e6:.1f} MB, deflate)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--dpi", type=int, default=1200)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "output")
    args = ap.parse_args()

    pythoncom.CoInitialize()
    dm = win32com.client.Dispatch("WIA.DeviceManager")
    scanners = list_scanners(dm)
    if not scanners:
        print("\nNo WIA scanners found. Check that the scanner is switched on, awake, and "
              "connected by USB, and that its maker's driver is installed.")
        return 1

    info = pick_scanner(scanners)
    print(f"\nConnecting to: {info.Properties('Name').Value}")
    device = info.Connect()

    dump_props("Device properties", device.Properties)
    print(f"\n  device has {device.Items.Count} item(s)")
    for i in range(1, device.Items.Count + 1):
        item = device.Items.Item(i)
        dump_props(f"Item {i} properties", item.Properties)
        print(f"  item {i} transfer formats: {transfer_formats(item)}")

    item = device.Items.Item(1)
    print("\n=== Summary ===")
    for label, pid in KEY_PROPS.items():
        p = find_prop(item.Properties, pid)
        print(f"  {label:<30} " + (f"= {p.Value}  valid: {describe_valid(p)}" if p else "(not offered)"))
    ox = find_prop(device.Properties, DPS_OPTICAL_XRES)
    oy = find_prop(device.Properties, DPS_OPTICAL_YRES)
    print(f"  {'Optical resolution':<30} = {ox.Value if ox else '?'} x {oy.Value if oy else '?'} "
          f"{'(reported by driver)' if ox else '(not reported by driver)'}")
    bw = find_prop(device.Properties, DPS_HORIZONTAL_BED_SIZE)
    bh = find_prop(device.Properties, DPS_VERTICAL_BED_SIZE)
    if bw and bh:
        print(f"  {'Max scan area':<30} = {bw.Value / 1000:.3f} x {bh.Value / 1000:.3f} in "
              f"({bw.Value * 0.0254:.1f} x {bh.Value * 0.0254:.1f} mm)")
    depths = valid_values(find_prop(item.Properties, IPA_DEPTH))
    print(f"  {'48-bit colour offered?':<30} = {'YES' if 48 in depths else 'no'} (depths: {depths})")
    xres = valid_values(find_prop(item.Properties, IPS_XRES))
    print(f"  {'1200 dpi offered?':<30} = {'YES' if 1200 in xres else 'NO'}")

    if not args.no_scan:
        test_scan(device, args.dpi, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
