"""Session numbering/resume/no-overwrite, and folder-import mode."""

import threading

import numpy as np
import pytest

from polascan import imageio, synth
from polascan.pipeline import Params, Pipeline
from polascan.scanner import FolderImportSource, ScannerError
from polascan.session import Session


def _scan(seed=1, n_dpi=200):
    rng = np.random.default_rng(seed)
    from polascan.formats import DEFAULT_FORMATS
    pls = synth.random_layout(rng, DEFAULT_FORMATS[1:3], 2, min_gap_mm=3)
    return synth.compose(pls, dpi=n_dpi, seed=seed)


def test_numbering_resumes_and_never_overwrites(tmp_path):
    s = _scan()
    res = Pipeline().run(s.image, s.dpi, Params())
    sess = Session(tmp_path)
    n1 = sess.claim_scan_number()
    rows = sess.save_crops(n1, res)
    assert [r["polaroid"] for r in rows] == [1, 2]
    # restart: a new Session object on the same folder continues the numbering
    sess2 = Session(tmp_path)
    assert sess2.resumed
    res2 = Pipeline().run(s.image, s.dpi, Params())
    rows2 = sess2.save_crops(sess2.claim_scan_number(), res2)
    assert [r["polaroid"] for r in rows2] == [3, 4]
    # lost session.json: numbering is re-derived from files on disk
    (tmp_path / "session.json").unlink()
    sess3 = Session(tmp_path)
    assert sess3.state.next_polaroid == 5 and sess3.state.next_scan == 3
    with pytest.raises(FileExistsError):
        imageio.save_tiff(tmp_path / "frames" / "polaroid_0001_frame.tif", s.image, s.dpi)


def test_tiff_roundtrip_keeps_dtype_and_dpi(tmp_path):
    a = (np.random.default_rng(0).integers(0, 65535, (50, 40, 3))).astype(np.uint16)
    p = imageio.save_tiff(tmp_path / "x.tif", a, 1200)
    b, dpi = imageio.load_scan(p)
    assert b.dtype == np.uint16 and np.array_equal(a, b) and abs(dpi - 1200) < 1e-6


def test_folder_import(tmp_path):
    watch = tmp_path / "vuescan"
    watch.mkdir()
    s = _scan()
    imageio.save_tiff(watch / "scan0001.tif", s.image, 300)
    src = FolderImportSource(watch, settle_s=0.3)
    got = src.scan(threading.Event())
    assert got.source_file.name == "scan0001.tif" and got.dpi == 300
    src.mark_done(got)
    cancel = threading.Event()
    threading.Timer(1.5, cancel.set).start()
    with pytest.raises(ScannerError) as e:
        src.scan(cancel)  # nothing new -> waits until cancelled
    assert e.value.kind == "cancelled"
    # already-imported list survives a restart
    src2 = FolderImportSource(watch, already_done=[str(got.source_file)], settle_s=0.3)
    cancel2 = threading.Event()
    threading.Timer(1.0, cancel2.set).start()
    with pytest.raises(ScannerError):
        src2.scan(cancel2)
