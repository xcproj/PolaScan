# Working on PolaScan

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .[dev]
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m pyflakes polascan tests tools
```

The full test run takes a few minutes, nearly all of it in `test_detection.py`. The window is tested without showing
it, with the demo scanner.

## Where things are

| Path | What it is |
| --- | --- |
| `polascan/` | Finding, cropping, cleaning and saving. Knows nothing about the window. |
| `polascan/scanner/` | Where scans come from: Windows scanners, a watched folder, the demo. |
| `polascan/gui/window.py` | The main window and the flow through it. |
| `polascan/gui/slab.py` | The coloured panel with the one button. |
| `polascan/gui/theme.py` | Every colour, size and font. |
| `polascan/gui/dots.py` | The dot numerals and the dot Polaroid. |
| `polascan/gui/settings.py` | What is remembered between runs. |
| `probe/scanner_probe.py` | Lists what a scanner can do and takes a test scan. |
| `tools/` | Accuracy sweeps, the app icon, the README's pictures and packing a release. |
| `licences/` | The licence texts that don't come with the libraries, and the README that goes with them. |

## Making a release

Change the version in `polascan/__init__.py` and the README, then run `.\build_exe.ps1`. It builds the app, adds the
licences and leaves `dist\PolaScan-<version>-windows.zip` ready to upload. Try the app from that zip first:
`PolaScan.exe --selftest <folder>` runs a demo scan and writes how it went to `selftest.txt`.

## House rules

- **Never lose a photo.** Don't overwrite files, keep the raw scan, and ask when unsure rather than guess quietly.
- **Nothing made up.** Repairs only use what's in the scan. No generative models.
- **Slow work goes in a `Job`** (`gui/jobs.py`), never on the window's thread.
- **Tests never touch real settings.** Give `Settings` a file of its own, as the `settings` fixture does.
- **Colours come from `theme.py`**, and words on them need a contrast of at least 4.5:1.
- **Words are plain.** Whole sentences that say what to do next.

A change to detection needs a test with a scan that failed before. `tools/eval_synth.py` checks accuracy over many
random scans.
