"""Finish a build: put everyone's licences next to the app, then zip it for a release. build_exe.ps1 runs this.

The licences come from the installed libraries, so they always match what was built. The LGPL and GPL don't come with
PySide6, so those two are kept in licences/, along with the README. A missing licence stops the build.
"""

from __future__ import annotations

import platform
import re
import shutil
import sys
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from polascan import __version__  # noqa: E402

APP = ROOT / "dist" / "PolaScan"

# name in the download: (library, its licence file)
FROM_LIBRARIES = {
    "NumPy.txt": ("numpy", "LICENSE.txt"),
    "OpenCV.txt": ("opencv-python", "LICENSE.txt"),
    "OpenCV third party.txt": ("opencv-python", "LICENSE-3RD-PARTY.txt"),
    "Pillow.txt": ("pillow", "LICENSE"),
    "PyInstaller.txt": ("pyinstaller", "COPYING.txt"),
    "imagecodecs.txt": ("imagecodecs", "LICENSE"),
    "tifffile.txt": ("tifffile", "LICENSE"),
    "pywin32 com.txt": ("pywin32", "com/License.txt"),
    "pywin32 pythonwin.txt": ("pywin32", "pythonwin/License.txt"),
    "pywin32 win32.txt": ("pywin32", "win32/License.txt"),
}
FROM_FILES = {
    "PolaScan.txt": ROOT / "LICENSE",
    "Allo font (OFL).txt": ROOT / "assets" / "fonts" / "OFL.txt",
    "LGPL-3.0.txt": ROOT / "licences" / "LGPL-3.0.txt",
    "GPL-3.0.txt": ROOT / "licences" / "GPL-3.0.txt",
    "Python.txt": Path(sys.base_prefix) / "LICENSE.txt",
}


def library_licence(library: str, name: str) -> Path:
    """The licence in a library's .dist-info, which newer packages keep in a licenses folder."""
    for f in metadata.files(library) or []:
        folder, _, rest = f.as_posix().partition("/")
        if folder.endswith(".dist-info") and rest.removeprefix("licenses/") == name:
            return Path(f.locate())
    raise SystemExit(f"{library} has no {name}. Find where its licence went and update tools/package.py.")


def add_licences(folder: Path) -> None:
    sources = {name: library_licence(*where) for name, where in FROM_LIBRARIES.items()} | FROM_FILES
    for path in sources.values():
        if not path.is_file():
            raise SystemExit(f"There's no licence at {path}.")
    folder.mkdir(exist_ok=True)
    for name, path in sources.items():
        shutil.copyfile(path, folder / name)

    def version(m: re.Match) -> str:
        return platform.python_version() if m[1] == "python" else metadata.version(m[1])

    readme = (ROOT / "licences" / "README.txt").read_text(encoding="utf-8")
    (folder / "README.txt").write_text(re.sub(r"\{([\w-]+)\}", version, readme), encoding="utf-8")


def make_zip(app: Path, out: Path) -> None:
    part = out.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(app.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(app.parent).as_posix())
    part.replace(out)


if __name__ == "__main__":
    if not (APP / "PolaScan.exe").is_file():
        raise SystemExit("Build the app first: .\\build_exe.ps1")
    add_licences(APP / "licences")
    out = APP.parent / f"PolaScan-{__version__}-windows.zip"
    make_zip(APP, out)
    print(f"Zipped: {out}")
