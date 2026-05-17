@echo off
REM Launch the built Windows app when available; otherwise run from source.
cd /d "%~dp0"

if exist "dist\ShearPrediction_GUI\ShearPrediction_GUI.exe" (
  start "" "dist\ShearPrediction_GUI\ShearPrediction_GUI.exe"
  exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo  [ERROR] No .venv found. Open README.md and run the venv + pip steps first,
  echo  [ERROR] or run build_gui_exe.bat to create the Windows executable.
  echo.
  pause
  exit /b 1
)

if not exist "gui_artifacts\models_5.joblib" goto export_artifacts
if not exist "gui_artifacts\models_8.joblib" goto export_artifacts
goto run_from_source

:export_artifacts
echo.
echo  [INFO] Missing model artifacts. Rebuilding gui_artifacts ...
echo.
".venv\Scripts\python.exe" export_ensemble_artifacts.py --out-dir gui_artifacts
if errorlevel 1 (
  echo.
  echo  [ERROR] Artifact export failed. Make sure the study Excel file matching 1-*.xlsx
  echo  [ERROR] is in this folder or the parent project folder.
  echo.
  pause
  exit /b 1
)

:run_from_source
".venv\Scripts\python.exe" ensemble_gui_tk.py
if errorlevel 1 pause
