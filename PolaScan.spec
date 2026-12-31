# PyInstaller spec - build with:  .\build_exe.ps1
# Produces dist\PolaScan\ with PolaScan.exe (GUI), polascan-cli.exe and scanner-probe.exe

from PyInstaller.utils.hooks import collect_all, collect_submodules

# imagecodecs loads its codec extensions lazily -> PyInstaller can't see them
ic_datas, ic_bins, ic_hidden = collect_all("imagecodecs")

EXCLUDES = [
    "tkinter", "matplotlib", "pytest", "IPython", "pandas", "scipy",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtQuick", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization",
    "PySide6.QtPdf", "PySide6.QtLocation", "PySide6.QtPositioning", "PySide6.QtSql",
    "PySide6.QtBluetooth", "PySide6.QtNetworkAuth", "PySide6.QtSerialPort",
]
HIDDEN = ["win32com", "win32com.client", "pythoncom", "pywintypes"] + collect_submodules("polascan") + ic_hidden


def analysis(script):
    return Analysis([script], pathex=["."], hiddenimports=HIDDEN, excludes=EXCLUDES, binaries=ic_bins,
                    datas=[("assets/polascan.png", "assets"), ("assets/icons", "assets/icons"),
                           ("assets/fonts", "assets/fonts"), ("assets/demo", "assets/demo"),
                           ("LICENSE", ".")] + ic_datas, noarchive=False)


gui = analysis("PolaScan.pyw")
cli = analysis("polascan_cli.py")
probe = analysis("probe/scanner_probe.py")

exes = []
for a, name, console in ((gui, "PolaScan", False), (cli, "polascan-cli", True), (probe, "scanner-probe", True)):
    pyz = PYZ(a.pure)
    exes.append(EXE(pyz, a.scripts, [], exclude_binaries=True, name=name, console=console,
                    icon="assets/polascan.ico", upx=False))

# Qt's on-screen keyboard: PyInstaller adds it, PolaScan never uses it, and unlike the rest of Qt here it is GPL only
for a in (gui, cli, probe):
    a.binaries = [b for b in a.binaries if "virtualkeyboard" not in b[0].lower()]

coll = COLLECT(*exes,
               gui.binaries, gui.datas, cli.binaries, cli.datas, probe.binaries, probe.datas,
               name="PolaScan", upx=False)
