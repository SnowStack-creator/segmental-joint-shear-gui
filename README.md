# Segmental-Joint Shear Capacity Prediction GUI

This repository contains a Windows-friendly Python/Tkinter graphical user interface for predicting the shear capacity of concrete segmental shear-key joints using the ensemble models developed in the accompanying manuscript.

Repository URL for citation in the manuscript:

```text
https://github.com/SnowStack-creator/segmental-joint-shear-gui
```

## Features

- Universal Ensemble prediction from the five core inputs: `N`, `sigma_n`, `fcu`, `Ak`, and `Asm`.
- Primary Ensemble prediction when all eight inputs are active: `N`, `sigma_n`, `fcu`, `R`, `Ak`, `Asm`, `rf`, and `E`.
- Stable metadata defaults for `R`, `rf`, and `E` in 5-input mode.
- Rendered equation images in the Results panel.
- Physical-meaning schematics for the input parameters.
- Training-range check against the study database range.
- Base-model prediction breakdown for transparent ensemble output.
- Copy button for exporting the current result summary.

## Quick Start

### Option 1: Download the Windows App

Download the release package from the repository Releases page, unzip it, and double-click:

```text
ShearPrediction_GUI.exe
```

### Option 2: Run From Source

Clone or download this repository, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
python ensemble_gui_tk.py
```

After the environment has been created once, Windows users can also double-click:

```text
run_gui.bat
```

The launcher uses the local virtual environment at `.venv\Scripts\python.exe`.

## Required Model Artifacts

The GUI expects:

```text
gui_artifacts/metadata.json
gui_artifacts/models_5.joblib
gui_artifacts/models_8.joblib
```

The current repository includes these artifacts so that the GUI can run without retraining. To regenerate them from the study database:

```powershell
.\.venv\Scripts\python.exe export_ensemble_artifacts.py --out-dir gui_artifacts
```

or explicitly:

```powershell
.\.venv\Scripts\python.exe export_ensemble_artifacts.py --data-file "path\to\1-YourDatabase.xlsx" --out-dir gui_artifacts
```

## Build Windows Executable

**Easiest:** double-click `build_gui_exe.bat` (sets `PYTHONNOUSERSITE=1` and runs PyInstaller).

Or manually:

```powershell
$env:PYTHONNOUSERSITE = "1"
.\.venv\Scripts\python.exe -m pip install -U pyinstaller
.\.venv\Scripts\python.exe -m PyInstaller ShearPrediction_GUI.spec --clean --noconfirm
```

The executable is created at:

```text
dist/ShearPrediction_GUI/ShearPrediction_GUI.exe
```

## Manuscript Text

Use this repository link in Section 6:

```text
https://github.com/SnowStack-creator/segmental-joint-shear-gui
```

Suggested figure captions:

```text
Fig. 17. GUI illustration for shear capacity prediction of segmental joints using the Universal Ensemble and Primary Ensemble models.

Fig. 18. GUI output results for representative specimens using the same input parameters reported in the experimental database.
```

## Notes

- The desktop GUI is a Tkinter application, not a web application. GitHub hosts the source code and release files; users run the app locally.
- The physical-meaning images are stored in `gui_assets`.
- The trained ensemble models and metadata are stored in `gui_artifacts`.
