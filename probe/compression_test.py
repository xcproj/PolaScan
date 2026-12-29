"""Does the HP driver's private "Compression Type" (WIA property 38921) JPEG-compress scans on the USB link?

Scans the same small region with each setting and measures 8x8 block edges (JPEG's fingerprint):
the jump between pixels across a block boundary vs. inside blocks. ~1.00 = no blocks; JPEG gives > 1.05.

    python probe/compression_test.py --region 20 20 40 40      (x y w h in mm from the top-left of the glass)
"""

import argparse
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polascan.imageio import save_tiff  # noqa: E402
from polascan.scanner.wia import WiaSource, list_devices  # noqa: E402

PRIVATE_COMPRESSION = 38921


def blockiness(img: np.ndarray) -> tuple[float, int]:
    """Best ratio over the 8 possible grid offsets (the JPEG grid starts wherever the scanner's strip did)."""
    g = img.astype(np.float64).mean(2) if img.ndim == 3 else img.astype(np.float64)
    out = []
    for axis in (0, 1):
        d = np.abs(np.diff(g, axis=axis)).mean(axis=1 - axis)  # mean jump between line k and k+1
        ratios = []
        for off in range(8):
            edge = d[off::8]
            inner = np.delete(d, np.s_[off::8])
            ratios.append(edge.mean() / max(inner.mean(), 1e-9))
        out.append((max(ratios), int(np.argmax(ratios))))
    return max(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", nargs=4, type=float, default=[20, 20, 40, 40], metavar=("X", "Y", "W", "H"))
    ap.add_argument("--dpi", type=int, default=1200)
    ap.add_argument("--values", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", default="probe_out")
    ap.add_argument("--device", help="WIA device id (default: first scanner)")
    ap.add_argument("--no-private", action="store_true", help="don't set the HP private compression property")
    a = ap.parse_args()
    devs = list_devices()
    if not devs and not a.device:
        sys.exit("no scanner found")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    dev_id = a.device or devs[0].device_id
    print(f"scanner: {dev_id}   region {a.region} mm at {a.dpi} dpi")
    imgs = {}
    for v in a.values:
        src = WiaSource(dev_id, a.dpi, tuple(a.region), extra_props={} if a.no_private else {PRIVATE_COMPRESSION: v})
        s = src.scan(threading.Event(), lambda m: None)
        imgs[v] = s.image
        r, off = blockiness(s.image)
        p = out / f"compression_{'escl' if a.no_private else v}.tif"
        if p.exists():
            p.unlink()
        save_tiff(p, s.image, a.dpi)
        print(f"  compression={v}: {s.image.shape[1]}x{s.image.shape[0]} {s.image.dtype}  "
              f"scan {s.meta['scan_s']:.1f} s   block-edge ratio {r:.3f} (offset {off})   -> {p}")
    if len(imgs) >= 2:
        a0, a1 = (imgs[v].astype(np.int16) for v in a.values[:2])
        if a0.shape == a1.shape:
            d = np.abs(a0 - a1)
            print(f"  difference between the two: mean {d.mean():.2f}, 99th pct {np.percentile(d, 99):.0f}, "
                  f"max {d.max()}")


if __name__ == "__main__":
    main()
