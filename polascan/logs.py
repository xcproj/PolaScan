"""A small log file, so a problem on someone else's computer can be looked into."""

from __future__ import annotations

import logging
import logging.handlers
import os
import platform
import sys
from pathlib import Path

from . import __version__


def log_folder() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Logs"
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "PolaScan" / "logs"


def start(folder: Path | None = None) -> Path | None:
    """Log to polascan.log, keeping the last few. Returns the file, or None if it can't be written."""
    folder = folder or log_folder()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(folder / "polascan.log", maxBytes=512_000, backupCount=3,
                                                       encoding="utf-8")
    except OSError:
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger = logging.getLogger("polascan")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.info("PolaScan %s, Python %s, %s", __version__, platform.python_version(), platform.platform())
    return folder / "polascan.log"
