"""Instant-film format priors.

Sizes are priors, not hard rules: detection validates candidates against them
and flags anything that doesn't match. All sizes are in millimetres, in the
format's canonical orientation (thick border at the bottom).

The defaults can be overridden by a ``formats.json`` file (same fields) next
to the app or in the session folder.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Format:
    key: str
    name: str
    frame_w: float
    frame_h: float
    image_w: float
    image_h: float
    image_top: float  # frame top edge -> image top edge

    @property
    def image_side(self) -> float:
        return (self.frame_w - self.image_w) / 2

    @property
    def image_bottom(self) -> float:
        return self.frame_h - self.image_h - self.image_top

    @property
    def has_thick_bottom(self) -> bool:
        return self.image_bottom > 1.5 * max(self.image_top, self.image_side)

    def borders(self) -> dict[str, float]:
        """Border widths per side in canonical orientation."""
        return {"top": self.image_top, "right": self.image_side,
                "bottom": self.image_bottom, "left": self.image_side}


DEFAULT_FORMATS = [
    Format("polaroid600", "Polaroid 600 / i-Type / SX-70", 88.0, 107.0, 77.0, 79.0, 6.0),
    Format("polaroidgo", "Polaroid Go", 54.0, 66.6, 47.0, 46.0, 5.0),
    Format("instaxmini", "Instax Mini", 54.0, 86.0, 46.0, 62.0, 6.5),
    Format("instaxsquare", "Instax Square", 72.0, 86.0, 62.0, 62.0, 6.5),
    Format("instaxwide", "Instax Wide", 108.0, 86.0, 99.0, 62.0, 6.5),
]


def load_formats(*search_dirs: Path | None) -> list[Format]:
    """Load formats.json from the first directory that has one, else defaults."""
    for d in search_dirs:
        if d is None:
            continue
        p = Path(d) / "formats.json"
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            return [Format(**f) for f in data]
    return list(DEFAULT_FORMATS)


def write_formats(path: Path, formats: list[Format]) -> None:
    path.write_text(json.dumps([asdict(f) for f in formats], indent=2), encoding="utf-8")


def _rel_err(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Max relative error between two orientation-agnostic size pairs."""
    a1, a2 = sorted(a)
    b1, b2 = sorted(b)
    return max(abs(a1 - b1) / b1, abs(a2 - b2) / b2)


def match_frame(w_mm: float, h_mm: float, formats: list[Format]) -> tuple[Format | None, float]:
    """Best format for a frame of the given size (any orientation) and its error."""
    best, best_err = None, float("inf")
    for f in formats:
        err = _rel_err((w_mm, h_mm), (f.frame_w, f.frame_h))
        if err < best_err:
            best, best_err = f, err
    return best, best_err


def match_image_area(w_mm: float, h_mm: float, formats: list[Format]) -> tuple[Format | None, float]:
    """Best format whose *image area* matches the size (used to spot a missed frame)."""
    best, best_err = None, float("inf")
    for f in formats:
        err = _rel_err((w_mm, h_mm), (f.image_w, f.image_h))
        if err < best_err:
            best, best_err = f, err
    return best, best_err


def by_key(formats: list[Format], key: str | None) -> Format | None:
    return next((f for f in formats if f.key == key), None)
