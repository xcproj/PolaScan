"""Processing pipeline: scan image -> detections with FRAME/PHOTO crops.

The pipeline is a list of stages operating on a ScanContext, so new steps
(e.g. colour calibration from a ColorChecker / ICC profile) can be inserted
without touching detection. Final geometry is serialisable (see
Detection.to_json) so outputs can be regenerated from the saved raw scans
with `reprocess_geometry` - no rescanning, no re-detection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import crop, detect, dust, fit, grow, refine, streaks
from .flags import describe_flags
from .formats import Format, by_key, load_formats, match_frame, match_image_area

REVIEW_FLAGS = {"partial", "merged", "split", "odd_size", "irregular", "frame_not_visible", "photo_band",
                "frame_estimated", "orientation_ambiguous"}
BLOB_FLAGS = {"odd_size", "frame_not_visible", "irregular", "weak_edge"}  # describe the photo-only outline


@dataclass
class Params:
    background: str = "dark"  # "dark" (black paper) or "light" (white lid)
    detect_dpi: float = 200.0
    sensitivity: float = 1.0
    edge_search_mm: float = 1.5
    photo_inset_px: float = 6.0
    review_threshold: float = 0.70
    expected_count: int = 0  # 0 = auto / off
    review_photo_fallback: bool = True  # PHOTO area guessed from the template -> review
    remove_streaks: bool = True  # subtract the haze lines that dust inside the scanner adds
    remove_dust: bool = True  # fill dust specks and fibres on the prints (originals are kept)

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Detection:
    frame_quad: np.ndarray  # oriented TL,TR,BR,BL in scan px
    photo_quad: np.ndarray  # oriented TL,TR,BR,BL in scan px (inset applied)
    format_key: str | None
    rotation_deg: float
    confidence: float
    flags: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    frame_img: np.ndarray | None = None
    photo_img: np.ndarray | None = None
    manual: bool = False
    keep: bool = True
    dust: list[np.ndarray] = field(default_factory=list)  # outlines of the filled specks, scan px
    dust_undo: dict = field(default_factory=dict)  # "frame"/"photo": original pixels of the filled spots

    @property
    def needs_review(self) -> bool:
        return bool(REVIEW_FLAGS & set(self.flags))

    def to_json(self, dpi: float) -> dict:
        c = self.frame_quad.mean(0)
        return {
            "frame_quad": np.round(self.frame_quad, 3).tolist(),
            "photo_quad": np.round(self.photo_quad, 3).tolist(),
            "format": self.format_key,
            "rotation_deg": round(self.rotation_deg, 2),
            "centre_mm": [round(c[0] / dpi * 25.4, 1), round(c[1] / dpi * 25.4, 1)],
            "confidence": round(self.confidence, 3),
            "flags": self.flags,
            "manual": self.manual,
            "metrics": self.metrics,
            "dust": dust.to_json(self.dust),
        }


@dataclass
class ScanResult:
    dpi: float
    detections: list[Detection]
    flags: list[str] = field(default_factory=list)
    preview: np.ndarray | None = None  # uint8 RGB, small
    preview_scale: float = 1.0  # preview px per scan px
    background: detect.Background | None = None
    debug: dict = field(default_factory=dict)

    review_photo_fallback: bool = True
    streaks: list[streaks.Streak] = field(default_factory=list)  # removed before cropping

    def needs_review(self, threshold: float) -> bool:
        return bool(self.review_reasons(threshold))

    def review_reasons(self, threshold: float) -> list[str]:
        out = [describe_flags([f]) for f in self.flags]
        for i, d in enumerate(self.detections, 1):
            if not d.keep or d.metrics.get("reviewed"):
                continue
            why = sorted(REVIEW_FLAGS & set(d.flags))
            if self.review_photo_fallback and "photo_fallback" in d.flags:
                why.append("photo_fallback")
            if why:
                out.append(f"#{i}: {describe_flags(why)}")
            elif d.confidence < threshold:
                out.append(f"#{i}: low confidence ({d.confidence:.2f})")
        return out


@dataclass
class ScanContext:
    image: np.ndarray
    dpi: float
    params: Params
    formats: list[Format]
    factor: int = 1
    small: np.ndarray | None = None
    background: detect.Background | None = None
    candidates: list[detect.Candidate] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    debug: dict = field(default_factory=dict)
    streaks: list[streaks.Streak] = field(default_factory=list)

    @property
    def ppm(self) -> float:
        return self.dpi / 25.4


# --------------------------------------------------------------------------- stages


class StreakStage:
    """Dust inside the scanner adds a fixed haze line along the scan; the crops come from a copy without
    it (the raw scan is saved as it came from the scanner, the correction goes into the geometry)."""

    name = "streaks"

    def __call__(self, ctx: ScanContext) -> None:
        if ctx.params.remove_streaks:
            ctx.streaks = streaks.find(ctx.image, ctx.dpi)
            ctx.image = streaks.remove(ctx.image, ctx.streaks)


class ColourStage:
    """Placeholder for future colour calibration (applied to ctx.image in place).

    A later version can load an ICC profile / ColorChecker matrix here. It is a
    no-op now so that scans stay exactly as the scanner delivered them.
    """

    name = "colour"

    def __init__(self, transform=None):
        self.transform = transform

    def __call__(self, ctx: ScanContext) -> None:
        if self.transform is not None:
            ctx.image = self.transform(ctx.image)


class DetectStage:
    name = "detect"

    def __call__(self, ctx: ScanContext) -> None:
        ctx.factor = max(1, int(round(ctx.dpi / ctx.params.detect_dpi)))
        ctx.small = detect.make_small(ctx.image, ctx.factor)
        ppm_small = ctx.ppm / ctx.factor
        if ctx.params.background == "light":  # prints are fitted as whole models in CropStage
            ctx.background = detect.estimate_background(cv2.GaussianBlur(ctx.small, (0, 0), 0.8), "light")
            if ctx.background.suspicious:
                ctx.flags.append("background_setting_suspicious")
            return
        ctx.candidates, ctx.background, dbg = detect.find_candidates(
            ctx.small, ppm_small, ctx.formats, ctx.params.background, ctx.params.sensitivity)
        ctx.debug.update(dbg)
        if ctx.background.suspicious:
            ctx.flags.append("background_setting_suspicious")


class CropStage:
    """Full-res refinement, straightening, orientation and PHOTO detection."""

    name = "crop"

    def __call__(self, ctx: ScanContext) -> None:
        if ctx.params.background == "light":
            fits = fit.locate(ctx.image, ctx.small, ctx.factor, ctx.dpi, ctx.formats, ctx.background.colour,
                              float(ctx.background.colour.mean()))
            ctx.detections = [detection_from_fit(ctx.image, ctx.dpi, F, ctx.params) for F in fits]
            if fit.unexplained(ctx.small, ctx.ppm / ctx.factor, ctx.factor, ctx.ppm, ctx.background.colour, fits):
                ctx.flags.append("something_missed")
        else:
            self._blobs(ctx)
        # reading order: rows (40 mm bands) top to bottom, then left to right
        ctx.detections.sort(key=lambda d: (round(d.frame_quad[:, 1].mean() / (ctx.ppm * 40)),
                                           d.frame_quad[:, 0].mean()))

    def _blobs(self, ctx: ScanContext) -> None:
        for cand in ctx.candidates:
            quad_full = detect.small_to_full(cand.quad, ctx.factor)
            grown = self._grow(ctx, cand, quad_full)
            if grown is not None:
                flags = [f for f in cand.flags if f not in BLOB_FLAGS] + grown.flags
                det = process_quad(ctx.image, ctx.dpi, grown.quad, ctx.background.colour, ctx.params,
                                   ctx.formats, flags, grown.format.key, refine_edges=False)
                det.metrics["frame_from_photo"] = True
                det.metrics["frame_edges"] = [round(z, 2) for z in grown.side_z]
                det.metrics["rectangularity"] = round(cand.rectangularity, 3)
                ctx.detections.append(det)
                continue
            det = process_quad(ctx.image, ctx.dpi, quad_full, ctx.background.colour,
                               ctx.params, ctx.formats, cand.flags, cand.format_key)
            det.metrics["rectangularity"] = round(cand.rectangularity, 3)
            if ({"photo_fallback", "photo_band"} & set(det.flags)) and "partial" not in det.flags:
                alt = self._try_tiling(ctx, det, cand.flags)
                if alt:
                    ctx.detections.extend(alt)
                    continue
            ctx.detections.append(det)

    @staticmethod
    def _grow(ctx, cand, quad_full):
        """White frames on the white lid: the outline found is the photo, not the frame. If it is the size
        of a picture area rather than a whole frame, find the frame edges outward from it."""
        if ctx.params.background != "light" and "frame_not_visible" not in cand.flags:
            return None
        w, h = crop.quad_size(detect.order_clockwise(quad_full))
        w_mm, h_mm = w / ctx.ppm, h / ctx.ppm
        _, e_frame = match_frame(w_mm, h_mm, ctx.formats)
        _, e_image = match_image_area(w_mm, h_mm, ctx.formats)
        if e_frame <= 0.04 or e_image >= min(0.15, e_frame):
            return None  # it's a whole frame (e.g. a black frame on the lid), or neither
        r = grow.frame_from_photo(ctx.image, ctx.ppm, detect.order_clockwise(quad_full), ctx.formats)
        if r is None or sum(z >= grow.STRONG_Z for z in r.side_z) < 2:
            return None
        return r

    @staticmethod
    def _try_tiling(ctx, det, flags):
        """The outline may be 2-3 identical Polaroids flush side by side whose union
        happens to match another format (2 Instax Mini = 1 Instax Wide). If the single
        reading has no clear photo area, try the split readings and keep the one whose
        parts all have a clear photo area."""
        q = det.frame_quad
        w_mm = np.linalg.norm(q[1] - q[0]) / ctx.ppm
        h_mm = np.linalg.norm(q[3] - q[0]) / ctx.ppm
        for f in ctx.formats:
            for fw, fh in ((f.frame_w, f.frame_h), (f.frame_h, f.frame_w)):
                for n in (2, 3):
                    for axis in ("x", "y"):
                        tw, th = (n * fw, fh) if axis == "x" else (fw, n * fh)
                        if max(abs(w_mm / tw - 1), abs(h_mm / th - 1)) > 0.03:
                            continue
                        parts = []
                        for i in range(n):
                            a, b = i / n, (i + 1) / n
                            if axis == "x":
                                pq = [q[0] + (q[1] - q[0]) * a, q[0] + (q[1] - q[0]) * b,
                                      q[3] + (q[2] - q[3]) * b, q[3] + (q[2] - q[3]) * a]
                            else:
                                pq = [q[0] + (q[3] - q[0]) * a, q[1] + (q[2] - q[1]) * a,
                                      q[1] + (q[2] - q[1]) * b, q[0] + (q[3] - q[0]) * b]
                            parts.append(process_quad(ctx.image, ctx.dpi, np.array(pq), ctx.background.colour,
                                                      ctx.params, ctx.formats, list(flags) + ["split"], f.key))
                        if all(p.format_key == f.key and not ({"photo_fallback", "photo_band"} & set(p.flags))
                               and p.metrics["photo_conf"] >= 0.6 for p in parts):
                            return parts
        return None


class DustStage:
    name = "dust"

    def __call__(self, ctx: ScanContext) -> None:
        if ctx.params.remove_dust:
            for d in ctx.detections:
                remove_dust(d, ctx.ppm)


class ValidateStage:
    name = "validate"

    def __call__(self, ctx: ScanContext) -> None:
        exp = ctx.params.expected_count
        if exp and len(ctx.detections) != exp:
            ctx.flags.append(f"expected {exp} Polaroids but found {len(ctx.detections)}")
        if not ctx.detections:
            ctx.flags.append("nothing_detected")


DEFAULT_STAGES = (StreakStage, ColourStage, DetectStage, CropStage, DustStage, ValidateStage)


class Pipeline:
    def __init__(self, stages=None):
        self.stages = list(stages) if stages is not None else [s() for s in DEFAULT_STAGES]

    def run(self, image, dpi, params: Params | None = None, formats=None, keep_images=True,
            preview_max=1800) -> ScanResult:
        params = params or Params()
        formats = formats or load_formats()
        ctx = ScanContext(image, float(dpi), params, formats)
        for stage in self.stages:
            stage(ctx)
        from .imageio import downscale
        preview = downscale(ctx.image, preview_max)
        if not keep_images:
            for d in ctx.detections:
                d.frame_img = d.photo_img = None
        return ScanResult(ctx.dpi, ctx.detections, ctx.flags, preview,
                          preview.shape[1] / ctx.image.shape[1], ctx.background, ctx.debug,
                          params.review_photo_fallback, ctx.streaks)


# --------------------------------------------------------------------------- per-quad processing


def _angle_deg(q: np.ndarray) -> float:
    up = (q[0] + q[1]) / 2 - (q[3] + q[2]) / 2
    return math.degrees(math.atan2(-up[0], -up[1])) % 360


def _corner_dev_deg(q: np.ndarray) -> float:
    dev = 0.0
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        ang = math.degrees(math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))
        dev = max(dev, abs(ang - 90))
    return dev


def process_quad(image, dpi, quad_full, bg_colour, params: Params, formats, flags=(),
                 format_key=None, refine_edges=True, manual=False) -> Detection:
    """Refine one frame quad and produce its FRAME and PHOTO crops."""
    ppm = dpi / 25.4
    if params.background == "light":
        F = fit.refit(image, dpi, quad_full, formats, snap=refine_edges)
        if F is not None:
            F.flags = list(flags) + F.flags
            return detection_from_fit(image, dpi, F, params, manual=manual)
    flags = list(flags)
    fits = []
    q = detect.order_clockwise(np.asarray(quad_full, np.float64))
    if refine_edges:
        q_ref, fits, _ = refine.refine_quad(image, q, bg_colour, ppm, params.edge_search_mm)
        if manual and np.abs(q_ref - q).max() > 1.0 * ppm:
            q_ref = q  # the user placed it; don't let a bad edge drag it away
        q = q_ref
        if any(not f.ok for f in fits):
            flags.append("weak_edge")

    w, h = crop.quad_size(q)
    fmt, size_err = match_frame(w / ppm, h / ppm, formats)
    if size_err > 0.08:
        fmt = None
    elif format_key and size_err > 0.04:
        fmt = by_key(formats, format_key) or fmt
    F = crop.warp(image, q, (w, h))
    pr = crop.find_photo(F, ppm, fmt, params.photo_inset_px)
    flags += pr.flags

    k = pr.k
    frame_img = np.ascontiguousarray(np.rot90(F, k))
    del F
    frame_oriented = np.roll(q, -k, axis=0)
    Hm = crop.homography(q, w, h)
    Hinv = np.linalg.inv(Hm)
    pq = np.hstack([pr.quad, np.ones((4, 1))]) @ Hinv.T
    photo_scan = pq[:, :2] / pq[:, 2:3]
    photo_oriented = np.roll(photo_scan, -k, axis=0)
    if fmt is not None:  # every print of a format comes out at the same size
        frame_oriented, photo_oriented = _snap_to_format(frame_oriented, photo_oriented, fmt, ppm,
                                                         params.photo_inset_px)
        frame_img = fit.warp_fixed(image, frame_oriented, fit.output_size(fmt, ppm))
        photo_img = fit.warp_fixed(image, photo_oriented,
                                   fit.output_size(fmt, ppm, params.photo_inset_px, photo=True))
    else:
        photo_img = crop.warp(image, photo_oriented)

    # ---- confidence
    if fits:
        side_q = [f.inlier_frac * (1 - 0.5 * min(1.0, (f.rms_mm if f.ok else 1) / 0.1)) if f.ok else 0.0
                  for f in fits]
        c_edge = float(np.mean(side_q))
    else:
        c_edge = 0.8
    lens = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    opp = max(abs(lens[0] - lens[2]) / max(lens[0], lens[2]), abs(lens[1] - lens[3]) / max(lens[1], lens[3]))
    c_shape = float(np.clip(1 - _corner_dev_deg(q) / 3.0, 0, 1) * np.clip(1 - opp / 0.03, 0, 1))
    c_size = float(np.clip(1 - (size_err - 0.03) / 0.09, 0, 1)) if fmt else 0.4
    conf = 0.35 * c_edge + 0.15 * c_shape + 0.20 * c_size + 0.20 * pr.conf + 0.10 * pr.orient_conf
    if set(flags) & REVIEW_FLAGS:
        conf *= 0.8
    if manual:
        flags.append("manual")

    metrics = {
        "frame_px": [frame_img.shape[1], frame_img.shape[0]],
        "photo_px": [photo_img.shape[1], photo_img.shape[0]],
        "size_err": round(float(size_err), 4),
        "edge_conf": round(c_edge, 3), "shape_conf": round(c_shape, 3),
        "photo_conf": round(pr.conf, 3), "orient_conf": round(pr.orient_conf, 3),
        "borders_mm": pr.borders_mm,
    }
    return Detection(frame_oriented, photo_oriented, fmt.key if fmt else None, _angle_deg(frame_oriented),
                     float(conf), sorted(set(flags), key=flags.index), metrics, frame_img, photo_img,
                     manual=manual)


def _snap_to_format(frame_q, photo_q, fmt: Format, ppm: float, inset_px: float):
    """The format's exact-size frame and picture (minus inset) at the measured centres and angles."""
    def pose(q):
        u = (q[1] - q[0]) + (q[2] - q[3])
        return q.mean(0), math.atan2(u[1], u[0])

    c, th = pose(frame_q)
    pc, pth = pose(photo_q)
    cs, sn = math.cos(th), math.sin(th)
    rel = np.array([[cs, sn], [-sn, cs]]) @ (pc - c) / ppm
    F = fit.Fit(fmt, c, th, rel, (pth - th + math.pi) % (2 * math.pi) - math.pi, 1.0)
    return F.frame_quad(ppm), F.photo_quad(ppm, inset_px)


def detection_from_fit(image, dpi, F: fit.Fit, params: Params, manual=False) -> Detection:
    """FRAME and PHOTO crops (fixed size for the format) of a fitted print."""
    ppm = dpi / 25.4
    f = F.format
    fq = F.frame_quad(ppm)
    pq = F.photo_quad(ppm, params.photo_inset_px)
    frame_img = fit.warp_fixed(image, fq, fit.output_size(f, ppm))
    photo_img = fit.warp_fixed(image, pq, fit.output_size(f, ppm, params.photo_inset_px, photo=True))
    flags = list(F.flags)
    conf = F.metrics.get("confidence", 0.8)
    if set(flags) & REVIEW_FLAGS:
        conf *= 0.8
    if manual:
        flags.append("manual")
    pcx, pcy = F.photo_centre
    m = {k: v for k, v in F.metrics.items() if k != "confidence"}
    m.update({
        "frame_px": [frame_img.shape[1], frame_img.shape[0]],
        "photo_px": [photo_img.shape[1], photo_img.shape[0]],
        "frame_mm": [round(v, 2) for v in F.size_mm()],
        "borders_mm": {"left": round(f.frame_w / 2 + pcx - f.image_w / 2, 2),
                       "top": round(f.frame_h / 2 + pcy - f.image_h / 2, 2),
                       "right": round(f.frame_w / 2 - pcx - f.image_w / 2, 2),
                       "bottom": round(f.frame_h / 2 - pcy - f.image_h / 2, 2)},
        "fitted": True,
    })
    return Detection(fq, pq, f.key, _angle_deg(fq), float(conf), sorted(set(flags), key=flags.index), m,
                     frame_img, photo_img, manual=manual)


def remove_dust(det: Detection, ppm: float) -> None:
    """Find dust on the PHOTO crop and fill it in both crops, keeping what's needed to undo it."""
    if det.frame_img is None or det.photo_img is None:
        return
    det.dust = dust.outlines(dust.find(det.photo_img, ppm), det.photo_quad)
    det.frame_img, frame_undo = dust.apply(det.frame_img, det.frame_quad, det.dust)
    det.photo_img, photo_undo = dust.apply(det.photo_img, det.photo_quad, det.dust)
    det.dust_undo = {"frame": frame_undo, "photo": photo_undo} if det.dust else {}
    det.metrics["dust_spots"] = len(det.dust)


def _align_order(quad: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Cyclic order of quad whose corners best match ref's (keeps orientation consistent)."""
    best = min(range(4), key=lambda k: np.linalg.norm(np.roll(quad, -k, axis=0) - ref, axis=1).sum())
    return np.roll(quad, -best, axis=0)


def apply_review(image, result: ScanResult, items, params: Params, formats, snap: bool = True) -> ScanResult:
    """Apply review edits. `items` have .index .quad .photo_quad .keep .modified .photo_modified
    (index None = added by the user). Unedited detections are kept as they are."""
    image = streaks.remove(image, result.streaks)
    bg = result.background.colour
    dets = []
    for it in items:
        orig = result.detections[it.index] if it.index is not None else None
        if orig is not None and not (it.modified or it.photo_modified):
            d = orig
        elif orig is None or it.modified:
            if not it.keep:
                continue
            d = process_quad(image, result.dpi, it.quad, bg, params, formats, refine_edges=snap, manual=True)
        else:
            d = orig
            if d.dust_undo:  # the photo area moved: dust is found again from scratch
                d.frame_img = dust.restore(d.frame_img, d.dust_undo["frame"])
                d.dust, d.dust_undo = [], {}
        if it.photo_modified and it.photo_quad is not None and it.keep:
            pq = np.asarray(it.photo_quad, np.float64)
            d.photo_quad = _align_order(pq, d.frame_quad) if it.modified else pq
            fmt = by_key(formats, d.format_key)
            size = fit.output_size(fmt, result.dpi / 25.4, params.photo_inset_px, photo=True) if fmt else None
            d.photo_img = crop.warp(image, d.photo_quad, size)
            d.metrics["photo_px"] = [d.photo_img.shape[1], d.photo_img.shape[0]]
            d.flags = [f for f in d.flags if f not in ("photo_fallback", "photo_size_mismatch")] + \
                      ([] if "manual" in d.flags else ["manual"])
        if params.remove_dust and d.keep and (orig is None or it.modified or it.photo_modified):
            remove_dust(d, result.dpi / 25.4)
        d.keep = it.keep
        d.metrics["reviewed"] = True
        dets.append(d)
    return ScanResult(result.dpi, dets, [], result.preview, result.preview_scale, result.background,
                      result.debug, result.review_photo_fallback, result.streaks)


def reprocess_geometry(image, geometry: list[dict], colour_stage: ColourStage | None = None,
                       streak_list: list[streaks.Streak] = ()):
    """Regenerate FRAME/PHOTO crops from saved geometry (e.g. after colour calibration)."""
    image = streaks.remove(image, list(streak_list))
    if colour_stage is not None and colour_stage.transform is not None:
        image = colour_stage.transform(image)
    out = []
    for g in geometry:
        fq, pq = np.array(g["frame_quad"]), np.array(g["photo_quad"])
        m = g.get("metrics", {})
        fs, ps = m.get("frame_px"), m.get("photo_px")
        frame = fit.warp_fixed(image, fq, tuple(fs)) if fs else crop.warp(image, fq)
        photo = fit.warp_fixed(image, pq, tuple(ps)) if ps else crop.warp(image, pq)
        spots = dust.from_json(g.get("dust"))
        out.append((dust.apply(frame, fq, spots)[0], dust.apply(photo, pq, spots)[0]))
    return out
