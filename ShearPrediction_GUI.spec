# PyInstaller spec for the Windows desktop build.
#
# Build from this folder:
#   .\.venv\Scripts\python.exe -m PyInstaller ShearPrediction_GUI.spec --clean --noconfirm
#
# Output:
#   dist\ShearPrediction_GUI\ShearPrediction_GUI.exe

from pathlib import Path
import site

from PyInstaller.building.build_main import Analysis, COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

# PyInstaller 6.20 checks the Python user-site directory during binary dependency
# preservation even when the current venv has user-site disabled. On this Windows
# workstation that directory can be access-denied, so keep the build isolated to
# the project venv.
site.getusersitepackages = lambda: ""

datas = []
binaries = []
hiddenimports = []

hiddenimports += [
    "matplotlib.backends.backend_agg",
    "PIL.Image",
    "PIL.ImageTk",
    "sklearn.ensemble._forest",
    "sklearn.ensemble._bagging",
    "sklearn.tree._classes",
    "sklearn.tree._tree",
    "sklearn.linear_model._base",
    "sklearn.pipeline",
    "sklearn.preprocessing._data",
    "joblib.numpy_pickle",
    "xgboost.sklearn",
]
hiddenimports += collect_submodules("xgboost", filter=lambda name: ".testing" not in name)
datas += collect_data_files("matplotlib", includes=["mpl-data/**/*"])
datas += collect_data_files("xgboost", includes=["VERSION"])
binaries += collect_dynamic_libs("xgboost")

root = Path(SPECPATH)

for path in (root / "gui_artifacts").glob("*"):
    if path.is_file():
        datas += [(path.resolve().as_posix(), "gui_artifacts")]

for path in (root / "gui_assets").glob("*"):
    if path.is_file():
        datas += [(path.resolve().as_posix(), "gui_assets")]

# Keep the dependency scan inside this venv only (avoids broken user-site trees on Windows).
_excludes = [
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "matplotlib.tests",
    "numpy.tests",
    "sklearn.tests",
    "scipy.tests",
    "pandas.tests",
    "setuptools",
    "distutils",
    "tkinter.test",
]

a = Analysis(
    ["ensemble_gui_tk.py"],
    pathex=[root.resolve().as_posix()],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ShearPrediction_GUI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ShearPrediction_GUI",
)
