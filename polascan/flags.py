"""Human-readable descriptions of detection flags."""

FLAG_TEXT = {
    "partial": "part of the picture is past the edge of the glass",
    "photo_seedless": "picture is blank or very pale - placed from the frame",
    "merged": "looks like several Polaroids merged together",
    "split": "touching Polaroids were separated - check the split",
    "odd_size": "size doesn't match any known format",
    "irregular": "outline isn't a clean rectangle",
    "frame_not_visible": "frame not visible - wrong background setting (dark/light)?",
    "weak_edge": "one edge was hard to find",
    "photo_fallback": "photo area estimated from the format template",
    "frame_estimated": "frame edges barely visible on the white lid - placed from the photo and the format size",
    "photo_band": "a frame-coloured strip runs through the photo - maybe two Polaroids",
    "photo_size_mismatch": "photo area size is unusual",
    "orientation_ambiguous": "couldn't tell which border is the bottom",
    "manual": "edited by you",
    "background_setting_suspicious": "the background doesn't look like the chosen dark/light setting",
    "something_missed": "something on the glass wasn't recognised - is a Polaroid missing?",
    "nothing_detected": "no Polaroids found",
    "seam": "",
}


def describe_flags(flags) -> str:
    return "; ".join(t for f in flags if (t := FLAG_TEXT.get(f, f)))
