Optional GUI assets (not required for predictions)

Banner (top of window, optional):

  banner.png  (or .jpg / .jpeg / .webp)
    — Shown as a fixed-height strip (108 px) under the window title bar; image is
      center-cropped to fill that strip so it does not push the rest of the UI off-screen.
    — Put the file in this folder: gui_assets/

Logo (green header bar, optional):

  logo.png

Parameter schematics (right panel)

  Recommended (two figures — switch/stack by input mode):
    parameter_meanings_core.png      (or .jpg / .jpeg / .webp)
      — Universal ensemble inputs: N, σn, fcu, Ak, Asm
      — Shown in 5-input mode; also top panel in 8-input mode when both files exist.

    parameter_meanings_extended.png  (or .jpg / .jpeg / .webp)
      — Primary-only inputs: R, rf, E
      — Shown under the core figure whenever this file exists (also in 5-input mode,
        with a note that those inputs use defaults until you switch to 8-input mode).

  Legacy (single combined figure for all modes):
    parameter_meanings.png  (or .jpg / .jpeg / .webp)
      — Used if parameter_meanings_core is missing, or as the core slot fallback.

Place files in gui_assets/ next to the script. For the PyInstaller build, they must end up
under _internal/gui_assets/ in the packaged folder (or fix the .spec datas step).
