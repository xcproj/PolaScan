"""Command-line tool.

    polascan process SCAN [SCAN ...] --out DIR [--background dark|light] [--debug]
                     [--expected N] [--dpi 1200] [--export png|jpg] [--strict]
    polascan reprocess DIR [--find-streaks]   regenerate crops from raw_scans/*.json geometry
    polascan synth OUT_DIR [--n 5]    write synthetic test scans (+ truth json)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import imageio, streaks
from .debug import save_debug
from .formats import load_formats
from .pipeline import Params, Pipeline, reprocess_geometry
from .session import Session


def cmd_process(a) -> int:
    session = Session(a.out)
    params = Params(background=a.background, expected_count=a.expected or 0,
                    photo_inset_px=a.inset, review_threshold=a.threshold)
    formats = load_formats(Path(a.out), Path(__file__).resolve().parent.parent)
    pipe = Pipeline()
    files = []
    for pat in a.scans:
        p = Path(pat)
        files += sorted(p.parent.glob(p.name)) if any(ch in p.name for ch in "*?[") else [p]
    files = [f for f in files if f.is_file()]
    if not files:
        print("no scan files matched", file=sys.stderr)
        return 2
    total_review = 0
    for f in files:
        t0 = time.perf_counter()
        img, dpi = imageio.load_scan(f)
        if dpi is None or a.force_dpi:
            if a.dpi is None:
                print(f"{f.name}: no dpi in file; pass --dpi", file=sys.stderr)
                return 2
            dpi = a.dpi
        res = pipe.run(img, dpi, params, formats)
        flagged = res.needs_review(params.review_threshold)
        total_review += flagged
        scan_no = session.claim_scan_number()
        raw = session.save_raw(scan_no, None, dpi, source_file=f) if a.copy_raw else None
        if a.debug:
            save_debug(session.debug, f"scan_{scan_no:03d}", res, params.review_threshold)
        if flagged and a.strict:
            for d in res.detections:
                if d.needs_review or d.confidence < params.review_threshold:
                    d.keep = False
        rows = session.save_crops(scan_no, res, a.export, raw.name if raw else f.name)
        session.save_geometry(scan_no, res, raw.name if raw else str(f))
        session.finish_scan()
        dt = time.perf_counter() - t0
        print(f"{f.name}: {len(res.detections)} found, {len(rows)} saved, "
              f"{'NEEDS REVIEW ' + str(res.flags) if flagged else 'ok'} ({dt:.1f}s)")
        for d in res.detections:
            print(f"   #{d.metrics.get('polaroid', '-')}: {d.format_key or 'unknown'} rot={d.rotation_deg:.1f} "
                  f"conf={d.confidence:.2f} {'KEPT' if d.keep else 'SKIPPED'} {','.join(d.flags)}")
        del img, res
    print(session.summary())
    return 1 if total_review and a.strict else 0


def cmd_reprocess(a) -> int:
    root = Path(a.dir)
    out = Path(a.out or root / "reprocessed")
    for g in sorted((root / "raw_scans").glob("scan_*.json")):
        data = json.loads(g.read_text(encoding="utf-8"))
        raw = root / "raw_scans" / Path(data["raw_file"]).name
        if not raw.exists():
            raw = Path(data["raw_file"])
        img, _ = imageio.load_scan(raw)
        found = [streaks.Streak.from_json(s) for s in data.get("streaks", [])]
        if a.find_streaks and "streaks" not in data:  # scanned before streaks were removed
            found = streaks.find(img, data["dpi"])
        crops = reprocess_geometry(img, data["polaroids"], streak_list=found)
        for pol, (frame, photo) in zip(data["polaroids"], crops):
            n = pol.get("polaroid") or 0
            imageio.save_tiff(out / "frames" / f"polaroid_{n:04d}_frame.tif", frame, data["dpi"])
            imageio.save_tiff(out / "photos" / f"polaroid_{n:04d}_photo.tif", photo, data["dpi"])
        print(f"{g.name}: {len(crops)} re-cropped" + (f", {len(found)} scanner streak(s) removed" if found else ""))
    return 0


def cmd_synth(a) -> int:
    from . import synth
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        s = synth.random_scan(a.seed + i, dpi=a.dpi, background=a.background)
        p = imageio.save_tiff(out / f"synth_{a.seed + i:03d}.tif", s.image, s.dpi)
        truth = [{"format": t.format_key, "angle": t.angle, "frame_quad": t.frame_quad.tolist(),
                  "photo_quad": t.photo_quad.tolist()} for t in s.truths]
        (out / f"synth_{a.seed + i:03d}.truth.json").write_text(json.dumps(truth, indent=1))
        print(p, len(s.truths), "polaroids")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="polascan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process", help="detect + crop saved scan files")
    p.add_argument("scans", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--background", choices=["dark", "light"], default="dark")
    p.add_argument("--expected", type=int, default=0)
    p.add_argument("--dpi", type=float, default=None, help="dpi if the file has none")
    p.add_argument("--force-dpi", action="store_true", help="ignore the file's dpi")
    p.add_argument("--inset", type=float, default=6.0, help="PHOTO inset in px")
    p.add_argument("--threshold", type=float, default=0.70, help="review confidence threshold")
    p.add_argument("--export", choices=["png", "jpg"], default=None)
    p.add_argument("--debug", action="store_true", help="save overlay images to OUT/debug")
    p.add_argument("--strict", action="store_true", help="don't save anything that needs review")
    p.add_argument("--copy-raw", action="store_true", help="copy the input scan into raw_scans/")
    p.set_defaults(fn=cmd_process)
    p = sub.add_parser("reprocess", help="re-crop from saved raw scans + geometry")
    p.add_argument("dir")
    p.add_argument("--out", default=None)
    p.add_argument("--find-streaks", action="store_true",
                   help="look for scanner streaks in scans whose geometry predates streak removal")
    p.set_defaults(fn=cmd_reprocess)
    p = sub.add_parser("synth", help="write synthetic test scans")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dpi", type=float, default=300)
    p.add_argument("--background", choices=["dark", "light"], default="dark")
    p.set_defaults(fn=cmd_synth)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
