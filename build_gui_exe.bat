@echo off
REM Build Windows onedir executable (PyInstaller). Run from this folder.
cd /d "%~dp0"
set PYTHONNOUSERSITE=1

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Missing .venv - see README.md
  pause
  exit /b 1
)

echo [INFO] Installing/updating PyInstaller in .venv ...
".venv\Scripts\python.exe" -m pip install -U pip pyinstaller
if errorlevel 1 exit /b 1

echo [INFO] Cleaning prior build ...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

echo [INFO] Building ShearPrediction_GUI.exe (may take several minutes) ...
".venv\Scripts\python.exe" -m PyInstaller ShearPrediction_GUI.spec --clean --noconfirm
if errorlevel 1 (
  echo [ERROR] PyInstaller failed. If the log mentions a user-site path, confirm PYTHONNOUSERSITE=1 is set.
  pause
  exit /b 1
)

if exist "dist\ShearPrediction_GUI\ShearPrediction_GUI.exe" (
  echo [OK] Build succeeded:
  echo      dist\ShearPrediction_GUI\ShearPrediction_GUI.exe
) else (
  echo [ERROR] Executable not found after build.
  pause
  exit /b 1
)

pause
