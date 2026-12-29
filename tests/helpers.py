import numpy as np

from polascan.pipeline import Params, Pipeline


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def evaluate(scan, params=None, **kw):
    """Run the pipeline on a SynthScan and match detections to ground truth."""
    params = params or Params(background=scan.background, photo_inset_px=0, **kw)
    res = Pipeline().run(scan.image, scan.dpi, params, keep_images=False)
    ppm = scan.dpi / 25.4
    matches = []
    used = set()
    for t in scan.truths:
        c = t.frame_quad.mean(0)
        best, bd = None, 1e18
        for i, d in enumerate(res.detections):
            dd = np.linalg.norm(d.frame_quad.mean(0) - c)
            if i not in used and dd < bd:
                best, bd = i, dd
        if best is None or bd > 5 * ppm:
            matches.append(None)
            continue
        used.add(best)
        d = res.detections[best]
        matches.append({
            "det": d,
            "frame_err_mm": float(np.abs(d.frame_quad - t.frame_quad).max() / ppm),
            "photo_err_mm": float(np.abs(d.photo_quad - t.photo_quad).max() / ppm),
            "angle_err": ang_diff(d.rotation_deg, t.angle),
            "format_ok": d.format_key == t.format_key,
        })
    return res, matches


def summarize(res, matches):
    lines = [f"detections={len(res.detections)} truths={len(matches)} scan_flags={res.flags}"]
    for m in matches:
        if m is None:
            lines.append("  MISSED")
        else:
            d = m["det"]
            lines.append(f"  fmt={d.format_key} ok={m['format_ok']} frame={m['frame_err_mm']:.3f}mm "
                         f"photo={m['photo_err_mm']:.3f}mm ang={m['angle_err']:.2f} conf={d.confidence:.2f} "
                         f"flags={d.flags}")
    return "\n".join(lines)
