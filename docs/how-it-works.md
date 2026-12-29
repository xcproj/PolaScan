# How it works

A scan goes through a list of stages in `polascan/pipeline.py`: streaks, colour (a hook that does nothing yet),
detect, crop, dust and validate. Each works on a shared `ScanContext`. The result is a `ScanResult` with one
`Detection` per Polaroid: its frame and picture outlines on the scan, its format, how sure it is, and flags.

## Finding them on a white lid (`fit.py`)

White frames on a white lid barely show. But every print of a format has the same size, so a rigid model of the frame
and picture is fitted, which leaves only the centre, the angle and which border is the thick one.

1. **Seeds.** Anything clearly unlike the lid is probably a picture. Dark or coloured frames, and blank pictures, seed
   from the whole print. Dark prints so close that they look like one shape are split first.
2. **Coarse pose.** Search the centre, angle and four orientations for the pose whose edges sit on the strongest
   changes in brightness.
3. **Frame.** At full resolution, find each side in about ten places and fit a line. A side at the edge of the glass or
   against another print may not show; the known size fills it in.
4. **Picture.** Find each edge from the border inwards. The picture is measured both ways round to settle which way
   is up.
5. **Fixed size.** Every print of a format comes out at the same size: at 1200 dpi, a Polaroid 600 frame is
   4157 × 5055 px and its picture 3626 × 3720 px, less the trim.

Last, if something as large as a print stands out from the lid and no fit covers it, the scan is flagged
(`something_missed`), so a Polaroid is never lost without a word.

## Finding them on black paper (`detect.py`, `refine.py`, `crop.py`)

1. Shrink the scan to about 200 dpi and sample the background colour from its border.
2. Everything unlike the background is a shape. Each one is thresholded again at half its own contrast, which opens
   the thin gaps between prints that nearly touch.
3. Each shape is checked against the known formats. One that looks like several prints is split, by shrinking it until
   it falls apart or by explaining it as a set of format-sized rectangles.
4. Edges are measured at full resolution to a fraction of a pixel, and corners are where the lines meet.
5. The frame is straightened, the picture is found inside it, and the thickest border goes to the bottom.

## When it asks

Each detection gets a confidence from how well its edges, shape, size, picture and orientation agree. You get to check
a scan when one falls below the limit in Settings, or when a flag says something is odd: prints that may be merged, a
picture past the edge of the glass, a guessed picture area, or a count that doesn't match. The flags are in `flags.py`.

## Cleaning

- **Scanner lines** (`streaks.py`). Dust inside a scanner leaves a faint straight line down the whole scan. It is
  measured and subtracted before cropping. The raw scan is saved as it came.
- **Dust** (`dust.py`). Small, sharp, light specks and fibres are filled from their surroundings. Soft highlights are
  left alone, and so are specks on a dark area beside a light, which could be sparks or stars.

## Saving (`session.py`)

A session is a folder. Crops are written first, to temporary files that are renamed when complete, and if one fails the
ones before it are removed, so trying again never leaves doubles. The raw scan follows in the background while you
swap the photos. Next to it, `scan_001.json` holds where everything was found, so `polascan reprocess` can make every
crop again without scanning. Numbering is also worked out from the files themselves, so losing `session.json` does no
harm.

To add a film format, or change one, put a `formats.json` in the session folder (see `formats.py`).
