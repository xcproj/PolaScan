"""Debug overlays: what was detected, drawn on a downscaled copy of the scan."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .pipeline import ScanResult

GREEN, ORANGE, RED, CYAN, BLUE = (40, 200, 60), (255, 150, 0), (230, 40, 40), (0, 200, 230), (60, 90, 255)


def overlay(result: ScanResult, threshold: float = 0.7, mask: np.ndarray | None = None) -> np.ndarray:
    img = result.preview.copy()
    s = result.preview_scale
    lw = max(1, round(img.shape[1] / 700))
    if mask is not None:
        m = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, BLUE, 1)
    for i, d in enumerate(result.detections, 1):
        col = RED if not d.keep else (ORANGE if (d.needs_review or d.confidence < threshold) else GREEN)
        fq = np.round(d.frame_quad * s).astype(np.int32)
        pq = np.round(d.photo_quad * s).astype(np.int32)
        cv2.polylines(img, [fq], True, col, lw + 1, cv2.LINE_AA)
        cv2.polylines(img, [pq], True, CYAN, lw, cv2.LINE_AA)
        # thick-border side marker: line between oriented BL and BR
        cv2.line(img, tuple(fq[3]), tuple(fq[2]), col, lw + 3, cv2.LINE_AA)
        cv2.circle(img, tuple(fq[0]), lw + 3, col, -1)  # oriented top-left
        c = fq.mean(0).astype(int)
        label = f"{i} {d.format_key or '?'} {d.confidence:.2f}"
        fs = 0.45 * lw
        cv2.putText(img, label, (c[0] - 60 * lw // 2, c[1]), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.putText(img, label, (c[0] - 60 * lw // 2, c[1]), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), lw, cv2.LINE_AA)
        if d.flags:
            txt = ",".join(d.flags)
            cv2.putText(img, txt, (c[0] - 60 * lw // 2, c[1] + int(18 * lw)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * lw, (0, 0, 0), lw + 2, cv2.LINE_AA)
            cv2.putText(img, txt, (c[0] - 60 * lw // 2, c[1] + int(18 * lw)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * lw, col, lw, cv2.LINE_AA)
    if result.flags:
        cv2.putText(img, " | ".join(result.flags), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)
    return img


def save_debug(folder: Path, stem: str, result: ScanResult, threshold: float = 0.7) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    mask = result.debug.get("mask")
    out = []
    p = folder / f"{stem}_overlay.jpg"
    cv2.imwrite(str(p), cv2.cvtColor(overlay(result, threshold, mask), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    out.append(p)
    if mask is not None:
        p = folder / f"{stem}_mask.png"
        cv2.imwrite(str(p), mask * 255)
        out.append(p)
    return out
