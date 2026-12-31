# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules


project_root = Path(SPEC).resolve().parent
opencv_data = collect_data_files("cv2")
model_data = [(str(path), "models") for path in (project_root / "models").glob("*.onnx")]
extra_data = model_data + [(str(project_root / "README.md"), "."), (str(project_root / "LICENSE"), ".")]

a = Analysis(
    [str(project_root / "app.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=opencv_data + extra_data,
    # NumPy 2.4 performs a few C-extension imports dynamically.  PyInstaller
    # does not discover these from the package's ``__init__`` modules, which
    # leaves a frozen build unable to import cv2 at startup.  Collecting the
    # small NumPy core module set keeps the EXE self-contained on machines
    # without Python installed.
    hiddenimports=[
        "PIL._tkinter_finder",
        "person_detector",
        "numpy._core._exceptions",
        "numpy._core._multiarray_umath",
        "numpy._core._dtype_ctypes",
    ] + collect_submodules("numpy._core"),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "scipy", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="FaceMosaicStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
)

