from __future__ import annotations

import io
import json
import os
import random
import sys
import traceback
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox, ttk

try:
    from PIL import Image, ImageTk
except Exception:  # noqa: BLE001 - optional dependency for nicer images
    Image = None
    ImageTk = None


def resolve_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resolve_artifact_dir(base: Path) -> Path:
    """
    Locate bundled artifacts in both dev and frozen (.exe) layouts.

    - Dev: ./gui_artifacts
    - PyInstaller onedir: ./_internal/gui_artifacts
    """
    candidates = [
        base / "gui_artifacts",
        base / "_internal" / "gui_artifacts",
    ]
    for p in candidates:
        if (p / "metadata.json").exists():
            return p
    return candidates[0]


def first_existing(paths: Iterable[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = {str(c).strip(): str(c).strip() for c in df.columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    lower = {c.lower(): c for c in cols.values()}
    for cand in candidates:
        key = cand.lower()
        if key in lower:
            return lower[key]
    return None


def pick_first_font_family(families: set[str], preferred: list[str]) -> str | None:
    for name in preferred:
        if name in families:
            return name
    return None


def weighted_prediction(models: dict, x: np.ndarray, weights: dict) -> float:
    pred = 0.0
    for model_name, w in weights.items():
        pred += w * float(models[model_name].predict(x)[0])
    return pred


def model_predictions(models: dict, x: np.ndarray, names: list[str]) -> dict[str, float]:
    return {name: float(models[name].predict(x)[0]) for name in names}


def format_model_breakdown(preds: dict[str, float]) -> str:
    short = {"ExtraTrees": "V_ET", "RF": "V_RF", "LR(OLS)": "V_LR", "XGBoost": "V_XG"}
    return "   ".join(f"{short.get(k, k)} {v:.1f}" for k, v in preds.items()) + "\n"


def format_model_breakdown_rich(preds: dict[str, float]) -> list[tuple[str, str]]:
    short = {"ExtraTrees": "ET", "RF": "RF", "LR(OLS)": "LR", "XGBoost": "XG"}
    segments: list[tuple[str, str]] = []
    for idx, (name, value) in enumerate(preds.items()):
        if idx:
            segments.append(("breakdown", "   "))
        suffix = short.get(name)
        if suffix:
            segments.append(("model_v", "V"))
            segments.append(("model_sub", suffix))
            segments.append(("breakdown", f" {value:.1f}"))
        else:
            segments.append(("breakdown", f"{name} {value:.1f}"))
    segments.append(("breakdown", "\n"))
    return segments


def ensemble_universal_latex(universal_w: dict[str, float]) -> str:
    et = float(universal_w["ExtraTrees"])
    rf = float(universal_w["RF"])
    lr = float(universal_w["LR(OLS)"])
    xg = float(universal_w["XGBoost"])
    return (
        r"\hat{{V}} = {:.4f}\,V_{{\mathrm{{ET}}}} + {:.4f}\,V_{{\mathrm{{RF}}}} + {:.4f}\,V_{{\mathrm{{LR}}}} + {:.4f}\,V_{{\mathrm{{XG}}}}"
    ).format(et, rf, lr, xg)


def ensemble_primary_latex(primary_w: dict[str, float]) -> str:
    et = float(primary_w["ExtraTrees"])
    lr = float(primary_w["LR(OLS)"])
    xg = float(primary_w["XGBoost"])
    return (
        r"\hat{{V}} = {:.4f}\,V_{{\mathrm{{ET}}}} + {:.4f}\,V_{{\mathrm{{LR}}}} + {:.4f}\,V_{{\mathrm{{XG}}}}"
    ).format(et, lr, xg)


def ensemble_universal_latex_lines(universal_w: dict[str, float], *, compact: bool) -> list[str]:
    et = float(universal_w["ExtraTrees"])
    rf = float(universal_w["RF"])
    lr = float(universal_w["LR(OLS)"])
    xg = float(universal_w["XGBoost"])
    if compact:
        return [
            r"\hat{{V}} = {:.4f}\,V_{{\mathrm{{ET}}}}".format(et),
            r"+\ {:.4f}\,V_{{\mathrm{{RF}}}}".format(rf),
            r"+\ {:.4f}\,V_{{\mathrm{{LR}}}}".format(lr),
            r"+\ {:.4f}\,V_{{\mathrm{{XG}}}}".format(xg),
        ]
    return [
        r"\hat{{V}} = {:.4f}\,V_{{\mathrm{{ET}}}} + {:.4f}\,V_{{\mathrm{{RF}}}}".format(et, rf),
        r"+\ {:.4f}\,V_{{\mathrm{{LR}}}} + {:.4f}\,V_{{\mathrm{{XG}}}}".format(lr, xg),
    ]


def ensemble_primary_latex_lines(primary_w: dict[str, float], *, compact: bool) -> list[str]:
    et = float(primary_w["ExtraTrees"])
    lr = float(primary_w["LR(OLS)"])
    xg = float(primary_w["XGBoost"])
    if compact:
        return [
            r"\hat{{V}} = {:.4f}\,V_{{\mathrm{{ET}}}}".format(et),
            r"+\ {:.4f}\,V_{{\mathrm{{LR}}}}".format(lr),
            r"+\ {:.4f}\,V_{{\mathrm{{XG}}}}".format(xg),
        ]
    return [
        r"\hat{{V}} = {:.4f}\,V_{{\mathrm{{ET}}}} + {:.4f}\,V_{{\mathrm{{LR}}}}".format(et, lr),
        r"+\ {:.4f}\,V_{{\mathrm{{XG}}}}".format(xg),
    ]


def ensemble_universal_result_latex_lines(universal_w: dict[str, float]) -> list[str]:
    return [f"({ensemble_universal_latex(universal_w)})"]


def ensemble_primary_result_latex_lines(primary_w: dict[str, float]) -> list[str]:
    return [f"({ensemble_primary_latex(primary_w)})"]


def ensemble_universal_plain(universal_w: dict[str, float]) -> str:
    return (
        "Universal: V_hat = {:.4f}*V_ET + {:.4f}*V_RF + {:.4f}*V_LR + {:.4f}*V_XG"
    ).format(
        float(universal_w["ExtraTrees"]),
        float(universal_w["RF"]),
        float(universal_w["LR(OLS)"]),
        float(universal_w["XGBoost"]),
    )


def ensemble_primary_plain(primary_w: dict[str, float]) -> str:
    return (
        "Primary: V_hat = {:.4f}*V_ET + {:.4f}*V_LR + {:.4f}*V_XG"
    ).format(
        float(primary_w["ExtraTrees"]),
        float(primary_w["LR(OLS)"]),
        float(primary_w["XGBoost"]),
    )


def ensemble_universal_display(universal_w: dict[str, float]) -> str:
    return (
        "V_hat = {:.4f} V_ET + {:.4f} V_RF + {:.4f} V_LR + {:.4f} V_XG"
    ).format(
        float(universal_w["ExtraTrees"]),
        float(universal_w["RF"]),
        float(universal_w["LR(OLS)"]),
        float(universal_w["XGBoost"]),
    )


def ensemble_primary_display(primary_w: dict[str, float]) -> str:
    return (
        "V_hat = {:.4f} V_ET + {:.4f} V_LR + {:.4f} V_XG"
    ).format(
        float(primary_w["ExtraTrees"]),
        float(primary_w["LR(OLS)"]),
        float(primary_w["XGBoost"]),
    )


def render_mathtext_to_pil(
    latex_inner: str,
    *,
    fontsize: int = 11,
    dpi: int = 130,
    fig_w_in: float = 11.5,
    fig_h_in: float = 0.72,
    facecolor: str = "#ffffff",
) -> "Image.Image | None":
    """
    Render one mathtext expression (latex_inner without wrapping $...$) to a PIL RGBA image.
    Requires Pillow; uses matplotlib mathtext when matplotlib is installed.
    """
    if Image is None:
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception:
        return None
    fig = Figure(figsize=(fig_w_in, fig_h_in), dpi=dpi)
    fig.patch.set_facecolor(facecolor)
    canvas = FigureCanvasAgg(fig)
    fig.text(0.01, 0.5, f"${latex_inner}$", va="center", fontsize=fontsize, math_fontfamily="stix")
    canvas.draw()
    buf = io.BytesIO()
    # pad_inches must be a scalar (matplotlib >=3.8 rejects per-side tuples here).
    fig.savefig(
        buf,
        format="png",
        bbox_inches="tight",
        pad_inches=0.14,
        facecolor=facecolor,
        edgecolor="none",
    )
    try:
        from matplotlib import pyplot as plt

        plt.close(fig)
    except Exception:
        pass
    buf.seek(0)
    try:
        return Image.open(buf).convert("RGBA")
    except Exception:
        return None


def render_math_lines_to_pil(
    latex_lines: list[str],
    *,
    fontsize: int = 14,
    dpi: int = 130,
    fig_w_in: float = 2.4,
    facecolor: str = "#ffffff",
    line_gap: float = 0.30,
    max_width_px: int | None = None,
) -> "Image.Image | None":
    """
    Render a wrapped equation block. Each list item is one mathtext line.
    This avoids clipped one-line formulas in narrow Tk panels.
    """
    if Image is None:
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception:
        return None
    if not latex_lines:
        return None

    fig_h_in = max(0.55, 0.28 + line_gap * len(latex_lines))
    fig = Figure(figsize=(fig_w_in, fig_h_in), dpi=dpi)
    fig.patch.set_facecolor(facecolor)
    canvas = FigureCanvasAgg(fig)
    if len(latex_lines) == 1:
        y_positions = [0.5]
    else:
        top = 0.86
        bottom = 0.16
        step = (top - bottom) / max(len(latex_lines) - 1, 1)
        y_positions = [top - i * step for i in range(len(latex_lines))]
    for y, line in zip(y_positions, latex_lines):
        fig.text(0.02, y, f"${line}$", va="center", ha="left", fontsize=fontsize, math_fontfamily="stix")
    canvas.draw()
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor=facecolor,
        edgecolor="none",
    )
    try:
        from matplotlib import pyplot as plt

        plt.close(fig)
    except Exception:
        pass
    buf.seek(0)
    try:
        img = Image.open(buf).convert("RGBA")
        if max_width_px is not None and img.width > max_width_px:
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.LANCZOS  # type: ignore[attr-defined]
            ratio = max_width_px / float(img.width)
            img = img.resize((max_width_px, max(1, int(img.height * ratio))), resample)
        return img
    except Exception:
        return None


class ToolTip:
    def __init__(self, widget: tk.Widget, text: str, *, delay_ms: int = 450) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: object | None = None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        if self._tip is not None:
            return
        x = self.widget.winfo_rootx() + 18
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{x}+{y}")
        tk.Label(
            tip,
            text=self.text,
            justify="left",
            background="#0f172a",
            foreground="#f8fafc",
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=5,
            font=("Segoe UI", 9),
        ).pack()
        self._tip = tip

    def _hide(self, _event: object | None = None) -> None:
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


class EnsembleGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()

        self.base_dir = resolve_base_dir()
        os.chdir(self.base_dir)

        self.title("Segmental-joint shear capacity prediction")
        self.minsize(1100, 700)

        self.artifact_dir = resolve_artifact_dir(self.base_dir)
        self.meta_path = self.artifact_dir / "metadata.json"
        self.models_5_path = self.artifact_dir / "models_5.joblib"
        self.models_8_path = self.artifact_dir / "models_8.joblib"

        if not (self.meta_path.exists() and self.models_5_path.exists() and self.models_8_path.exists()):
            messagebox.showerror(
                "Missing artifacts",
                "gui_artifacts/ is incomplete.\n\n"
                "Run:\n"
                "  .\\.venv\\Scripts\\python.exe export_ensemble_artifacts.py\n\n"
                "Then rebuild the .exe (or rerun the script).",
            )
            self.destroy()
            raise SystemExit(1)

        try:
            self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.models_5 = joblib.load(self.models_5_path)
            self.models_8 = joblib.load(self.models_8_path)
        except Exception:
            log_path = self.base_dir / "ShearPrediction_GUI_error.log"
            try:
                log_path.write_text(
                    "Failed during GUI artifact/model loading.\n\n"
                    f"base_dir: {self.base_dir}\n"
                    f"artifact_dir: {self.artifact_dir}\n"
                    f"metadata: {self.meta_path} exists={self.meta_path.exists()}\n"
                    f"models_5: {self.models_5_path} exists={self.models_5_path.exists()}\n"
                    f"models_8: {self.models_8_path} exists={self.models_8_path.exists()}\n\n"
                    + traceback.format_exc(),
                    encoding="utf-8",
                )
            except Exception:
                pass
            raise

        self.feature_cols_5: list[str] = self.metadata["feature_cols_5"]
        self.feature_cols_8: list[str] = self.metadata["feature_cols_8"]
        self.primary_w: dict[str, float] = self.metadata["primary_weights_eq4"]
        self.universal_w: dict[str, float] = self.metadata["universal_weights_eq6"]
        self.impute: dict[str, float] = self.metadata["imputation_constants"]

        self._exp_df: pd.DataFrame | None = None
        self._feature_ranges: dict[str, tuple[float, float]] | None = None
        self._last_result_text = ""

        # Hold PhotoImage refs so stacked schematics are not garbage-collected.
        self._schematic_photos: list[object] = []

        # Mathtext equation images (results + help); keep refs on self.
        self._equation_image_refs: list[object] = []
        self._results_photo_univ: object | None = None
        self._results_photo_prim: object | None = None
        self._help_photo_univ: object | None = None
        self._help_photo_prim: object | None = None

        self._banner_pil: object | None = None  # PIL.Image.Image when Pillow is installed
        self._banner_photo: object | None = None
        self._banner_job: str | None = None
        self._banner_applied_w = 0

        families = set(tkfont.families(root=self))
        ui_family = pick_first_font_family(
            families,
            [
                "Segoe UI Variable Text",
                "Segoe UI Variable Display",
                "Segoe UI Variable",
                "Segoe UI",
                "Inter",
                "Cascadia UI",
                "Microsoft YaHei UI",
                "Tahoma",
            ],
        ) or "Segoe UI"

        self._configure_style(ui_family=ui_family)
        self._build_ui(ui_family=ui_family)

    def _prepare_equation_assets(self) -> None:
        """Build rendered ensemble formulas (matplotlib mathtext → PNG) when dependencies allow."""
        self._equation_image_refs.clear()
        self._results_photo_univ = None
        self._results_photo_prim = None
        self._help_photo_univ = None
        self._help_photo_prim = None
        if Image is None or ImageTk is None:
            return
        bg_res = "#f8fafc"
        bg_help = "#ffffff"
        u_pil_r = render_math_lines_to_pil(
            ensemble_universal_result_latex_lines(self.universal_w),
            facecolor=bg_res,
            fig_w_in=5.0,
            fontsize=9,
            dpi=180,
            line_gap=0.22,
            max_width_px=325,
        )
        p_pil_r = render_math_lines_to_pil(
            ensemble_primary_result_latex_lines(self.primary_w),
            facecolor=bg_res,
            fig_w_in=4.0,
            fontsize=9,
            dpi=180,
            line_gap=0.22,
            max_width_px=250,
        )
        u_pil_h = render_math_lines_to_pil(
            ensemble_universal_latex_lines(self.universal_w, compact=False),
            facecolor=bg_help,
            fig_w_in=3.9,
            fontsize=12,
            dpi=160,
            line_gap=0.34,
            max_width_px=316,
        )
        p_pil_h = render_math_lines_to_pil(
            ensemble_primary_latex_lines(self.primary_w, compact=False),
            facecolor=bg_help,
            fig_w_in=3.9,
            fontsize=12,
            dpi=160,
            line_gap=0.34,
            max_width_px=313,
        )
        if u_pil_r is not None:
            ph = ImageTk.PhotoImage(u_pil_r)
            self._equation_image_refs.append(ph)
            self._results_photo_univ = ph
        if p_pil_r is not None:
            ph = ImageTk.PhotoImage(p_pil_r)
            self._equation_image_refs.append(ph)
            self._results_photo_prim = ph
        if u_pil_h is not None:
            ph = ImageTk.PhotoImage(u_pil_h)
            self._equation_image_refs.append(ph)
            self._help_photo_univ = ph
        if p_pil_h is not None:
            ph = ImageTk.PhotoImage(p_pil_h)
            self._equation_image_refs.append(ph)
            self._help_photo_prim = ph

    def _results_univ_segments(self) -> list[tuple[str, object]]:
        lines: list[tuple[str, object]] = [("h1", "U.Ensemble\n")]
        if self._results_photo_univ is not None:
            lines.append(("img", self._results_photo_univ))
            lines.append(("copy_only", f"({ensemble_universal_display(self.universal_w)})\n"))
        else:
            lines.append(("formula", f"({ensemble_universal_display(self.universal_w)})\n"))
        return lines

    def _results_prim_segments(self) -> list[tuple[str, object]]:
        lines: list[tuple[str, object]] = [("h1", "P.Ensemble\n")]
        if self._results_photo_prim is not None:
            lines.append(("img", self._results_photo_prim))
            lines.append(("copy_only", f"({ensemble_primary_display(self.primary_w)})\n"))
        else:
            lines.append(("formula", f"({ensemble_primary_display(self.primary_w)})\n"))
        return lines

    def _configure_style(self, *, ui_family: str) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # Typography: card titles > body; slightly smaller default body reads more “designed” on Windows.
        ui_font = (ui_family, 10)
        title_font = (ui_family, 13, "bold")
        small_font = (ui_family, 9)

        style.configure(".", font=ui_font)
        style.configure("TLabel", font=ui_font, foreground="#334155")
        style.configure("TRadiobutton", font=ui_font)
        style.configure("TButton", font=ui_font, padding=(10, 7))

        style.configure("Unit.TLabel", font=small_font, foreground="#5b6570")

        # Input grid: same soft background as labels (no white “tiles” beside entries).
        inp_bg = "#f1f4f8"
        style.configure("InputGrid.TFrame", background=inp_bg)
        style.configure("InputGrid.TLabel", font=(ui_family, 11), foreground="#1e293b", background=inp_bg)
        style.configure("InputGridUnit.TLabel", font=(ui_family, 9), foreground="#64748b", background=inp_bg)
        style.configure("InputCaption.TLabel", font=(ui_family, 10, "bold"), foreground="#0f6b3a", background=inp_bg)
        style.configure("InputSubcaption.TLabel", font=(ui_family, 9), foreground="#475569", background=inp_bg)
        style.configure(
            "InputPane.TRadiobutton",
            font=(ui_family, 10),
            background=inp_bg,
            foreground="#1e293b",
        )
        style.map(
            "InputPane.TRadiobutton",
            background=[("active", inp_bg), ("selected", inp_bg), ("!disabled", inp_bg)],
            indicatorcolor=[("selected", "#0f6b3a"), ("!selected", "#94a3b8")],
        )

        style.configure("Invalid.TEntry", fieldbackground="#ffe8e8")

        # Softer, more "app-like" surfaces
        style.configure("TFrame", background="#f3f5f7")
        style.configure("SchematicSlot.TFrame", background="#ffffff")
        style.configure(
            "TLabelframe",
            font=title_font,
            background="#ffffff",
        )
        style.configure(
            "TLabelframe.Label",
            font=title_font,
            foreground="#0f172a",
            background="#ffffff",
            padding=(10, 0, 8, 4),
        )
        # Used as labelframe labelwidget so title bar gets reliable padding on all platforms.
        style.configure(
            "CardTitle.TLabel",
            font=title_font,
            foreground="#0f172a",
            background="#ffffff",
        )
        style.configure("CardTitleBar.TFrame", background="#ffffff")
        style.configure("ResultsStack.TFrame", background="#ffffff")
        style.configure("TLabel", background="#ffffff", foreground="#334155")
        style.configure("TRadiobutton", background="#ffffff", foreground="#334155")
        style.configure("TEntry", font=(ui_family, 11), fieldbackground="#ffffff")

        style.map(
            "TButton",
            foreground=[("disabled", "#9aa4b2"), ("!disabled", "#0f172a")],
            background=[("active", "#e8eef6"), ("!disabled", "#ffffff")],
        )

        style.configure(
            "Accent.TButton",
            font=(ui_family, 11, "bold"),
            foreground="#ffffff",
            background="#0f6b3a",
            padding=(16, 9),
        )
        style.map(
            "Accent.TButton",
            foreground=[("disabled", "#dfe7e3"), ("!disabled", "#ffffff")],
            background=[("pressed", "#0a5230"), ("active", "#0d5a32"), ("!disabled", "#0f6b3a")],
        )

        style.configure(
            "Copy.TButton",
            font=(ui_family, 10, "bold"),
            foreground="#0d5a32",
            background="#edf7f1",
            padding=(12, 5),
        )
        style.map(
            "Copy.TButton",
            foreground=[("disabled", "#8aa095"), ("!disabled", "#0d5a32")],
            background=[("pressed", "#c7e8d5"), ("active", "#d9efe3"), ("!disabled", "#edf7f1")],
        )

        style.configure("Caption.TLabel", font=(ui_family, 11, "bold"), foreground="#0f6b3a", background="#ffffff")
        style.configure(
            "ResultsTitle.TLabel",
            font=(ui_family, 12, "bold"),
            foreground="#0d5a32",
            background="#ffffff",
        )
        style.configure("Subcaption.TLabel", font=(ui_family, 10), foreground="#64748b", background="#ffffff")
        # Right-pane schematic section titles (slightly larger than body).
        style.configure(
            "Section.TLabel",
            font=(ui_family, 11, "bold"),
            foreground="#0f172a",
            background="#ffffff",
        )
        style.configure(
            "Help.TLabel",
            font=(ui_family, 10),
            foreground="#475569",
            background="#ffffff",
        )

    def _build_ui(self, *, ui_family: str) -> None:
        self._prepare_equation_assets()
        root_bg = "#eef2f7"
        self.configure(bg=root_bg)

        # Optional banner: fixed-height strip (does not steal space from inputs/results).
        self._banner_pil = None
        self._banner_photo = None
        self._banner_job: str | None = None
        self._banner_last_w = -1
        self._banner_label: tk.Label | None = None
        self._banner_outer: tk.Frame | None = None

        banner_path = self._first_gui_asset("banner")
        if banner_path is not None and Image is not None and ImageTk is not None:
            try:
                self._banner_pil = Image.open(banner_path).convert("RGBA")
                self._banner_outer = tk.Frame(self, bg="#050505", height=108)
                self._banner_outer.pack(side="top", fill="x")
                self._banner_outer.pack_propagate(False)
                self._banner_label = tk.Label(
                    self._banner_outer, bg="#050505", borderwidth=0, highlightthickness=0
                )
                self._banner_label.pack(fill="both", expand=True)
                self._banner_outer.bind("<Configure>", self._debounced_refresh_banner, add="+")
                self.after(80, self._refresh_banner_photo)
                tk.Frame(self, height=3, bg="#0f6b3a").pack(side="top", fill="x")
            except Exception:
                self._banner_pil = None
                self._banner_label = None
                self._banner_outer = None

        header = tk.Frame(self, bg="#0f6b3a", height=72)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)

        title_wrap = tk.Frame(header, bg="#0f6b3a")
        title_wrap.pack(side="left", fill="both", expand=True, padx=(18, 18), pady=12)

        logo_path = self._first_gui_asset("logo")
        if logo_path and Image is not None:
            try:
                img = Image.open(logo_path).convert("RGBA")
                img.thumbnail((56, 56))
                self._logo_img = ImageTk.PhotoImage(img)
                tk.Label(title_wrap, image=self._logo_img, bg="#0f6b3a").pack(side="left", padx=(0, 12))
            except Exception:
                self._logo_img = None
        else:
            self._logo_img = None

        tk.Label(
            title_wrap,
            text="Segmental-joint shear capacity prediction",
            fg="white",
            bg="#0f6b3a",
            font=(ui_family, 17, "bold"),
        ).pack(anchor="w")

        tk.Label(
            self,
            text="This GUI is developed by College of Civil Engineering of Nanjing Forestry University (k.zheng@njfu.edu.cn)",
            fg="#1d2f8f",
            bg=root_bg,
            font=(ui_family, 9, "bold"),
        ).pack(side="bottom", fill="x", padx=18, pady=(0, 3))

        body = ttk.Frame(self, padding=(18, 10, 18, 6))
        body.pack(fill="both", expand=True)

        paned = ttk.Panedwindow(body, orient="horizontal")
        paned.pack(fill="both", expand=True)
        self._main_paned = paned

        left = ttk.Frame(paned, padding=0)
        right = ttk.Frame(paned, padding=0)
        # Equal weights only affect *extra* space; sash must be set for a true 50/50 start.
        paned.add(left, weight=1)
        paned.add(right, weight=1)

        def _try_set_equal_paned_sash() -> None:
            try:
                pw = int(self._main_paned.winfo_width())
                if pw < 320:
                    self.after(100, _try_set_equal_paned_sash)
                    return
                # Left pane wider: more room for inputs + results; right = schematics (~58% / 42%).
                self._main_paned.sashpos(0, int(pw * 0.58))
            except tk.TclError:
                pass

        self.after(200, _try_set_equal_paned_sash)

        # Left: inputs + actions + results (pack so Results always gets leftover height).
        left_title_bar = ttk.Frame(left, style="CardTitleBar.TFrame")
        ttk.Label(left_title_bar, text="Inputs & prediction", style="CardTitle.TLabel").pack(
            side="left", padx=(16, 12), pady=(10, 8)
        )
        left_card = ttk.Labelframe(left, labelwidget=left_title_bar, padding=(18, 14, 20, 18))
        left_card.pack(fill="both", expand=True)

        # Inside left pane: keep inputs compact so one-line formulas fit in Results.
        content_row = ttk.Frame(left_card)
        content_row.pack(side="top", fill="both", expand=True)
        content_row.columnconfigure(0, weight=2, minsize=330)
        content_row.columnconfigure(1, weight=3, minsize=390)
        content_row.rowconfigure(0, weight=1)

        input_col = ttk.Frame(content_row, style="InputGrid.TFrame")
        input_col.grid(row=0, column=0, sticky="nsew", padx=(8, 12), pady=0)

        result_col = ttk.Frame(content_row, style="ResultsStack.TFrame")
        result_col.grid(row=0, column=1, sticky="nsew", padx=(12, 8), pady=0)
        result_col.columnconfigure(0, weight=1)

        mode_block = ttk.Frame(input_col, style="InputGrid.TFrame")
        mode_block.pack(side="top", fill="x", padx=(10, 6))

        ttk.Label(mode_block, text="Input mode", style="InputCaption.TLabel").pack(anchor="w", padx=(4, 0), pady=(0, 4))

        self.mode_var = tk.StringVar(value="5")
        ttk.Radiobutton(
            mode_block,
            text="5 core inputs (Universal only)",
            value="5",
            variable=self.mode_var,
            command=self._on_mode_change,
            style="InputPane.TRadiobutton",
        ).pack(anchor="w", fill="x", padx=(4, 0))
        ttk.Radiobutton(
            mode_block,
            text="8 full inputs (Universal + Primary)",
            value="8",
            variable=self.mode_var,
            command=self._on_mode_change,
            style="InputPane.TRadiobutton",
        ).pack(anchor="w", fill="x", padx=(4, 0), pady=(6, 0))

        self.mode_hint = ttk.Label(
            mode_block,
            style="InputSubcaption.TLabel",
            justify="left",
            wraplength=280,
        )
        self.mode_hint.pack(anchor="w", padx=(4, 0), pady=(6, 4), fill="x")

        def _on_input_col_configure(event: object) -> None:
            if getattr(event, "widget", None) is not input_col:
                return
            w = int(getattr(event, "width", 0)) - 20
            if w > 100:
                self.mode_hint.configure(wraplength=w)

        input_col.bind("<Configure>", _on_input_col_configure, add="+")

        inputs_wrap = ttk.Frame(input_col, style="InputGrid.TFrame")
        inputs_wrap.columnconfigure(2, weight=1)

        self.entries: dict[str, ttk.Entry] = {}
        self.entry_vars: dict[str, tk.StringVar] = {}

        defaults = {
            "N": 3.0,
            "σn": 1.0,
            "fcu": 44.24,
            "Ak": 4000.0,
            "Asm": 175053.4,
            "R": float(self.impute["R_mean"]),
            "rf": float(self.impute["rf_mode"]),
            "E": float(self.impute["E_mode"]),
        }

        units = {
            "N": "(—)",
            "σn": "(MPa)",
            "fcu": "(MPa)",
            "Ak": "(mm²)",
            "Asm": "(mm²)",
            "R": "(—)",
            "rf": "(0/1)",
            "E": "(0/1)",
        }
        tooltips = {
            "N": "Number of shear keys.",
            "σn": "Normal/lateral pressure on the joint, in MPa.",
            "fcu": "Concrete cube compressive strength, in MPa.",
            "R": "Depth-to-height ratio, R = D/H.",
            "Ak": "Root area of shear keys, in mm².",
            "Asm": "Plain joint surface area, in mm².",
            "rf": "Reinforcement flag: 0 = unreinforced, 1 = reinforced.",
            "E": "Joint condition flag: 0 = dry, 1 = epoxy.",
        }

        row_cursor = 0
        for col in self.feature_cols_8:
            name_label = ttk.Label(inputs_wrap, text=f"{col}", style="InputGrid.TLabel")
            name_label.grid(row=row_cursor, column=0, sticky="e", padx=(0, 10), pady=1)
            ToolTip(name_label, tooltips.get(col, col))
            ttk.Label(inputs_wrap, text=units.get(col, ""), style="InputGridUnit.TLabel").grid(
                row=row_cursor, column=1, sticky="w", padx=(0, 10), pady=1
            )

            var = tk.StringVar(value=str(defaults[col]))
            self.entry_vars[col] = var
            ent = ttk.Entry(inputs_wrap, textvariable=var, width=18)
            ent.grid(row=row_cursor, column=2, sticky="w", pady=1)
            ToolTip(ent, tooltips.get(col, col))
            self.entries[col] = ent

            row_cursor += 1

        btn_row = ttk.Frame(input_col, style="InputGrid.TFrame")
        btn_row.columnconfigure(2, weight=1)
        ttk.Button(btn_row, text="Random parameters", command=self._random_parameters).pack(side="left")
        ttk.Button(btn_row, text="Predict Vu", command=self._predict, style="Accent.TButton").pack(
            side="left", padx=(12, 0)
        )
        btn_row.pack(side="bottom", fill="x", pady=(6, 0))
        inputs_wrap.pack(side="top", fill="both", expand=True)

        # Padded title row (same idea as card labelwidget — avoids flush edge).
        results_title_row = ttk.Frame(result_col, style="ResultsStack.TFrame")
        results_title_row.grid(row=0, column=0, sticky="ew", padx=(10, 10), pady=(4, 6))
        ttk.Label(results_title_row, text="Results", style="ResultsTitle.TLabel").pack(side="left", anchor="w", padx=(4, 0))
        ttk.Button(results_title_row, text="Copy result", command=self._copy_results, style="Copy.TButton").pack(side="right", padx=(8, 0))

        results_inner = ttk.Frame(result_col, style="ResultsStack.TFrame", padding=(10, 0, 10, 10))
        results_inner.grid(row=1, column=0, sticky="nsew")
        result_col.rowconfigure(1, weight=1)
        result_col.columnconfigure(0, weight=1)

        results_rim = tk.Frame(results_inner, bg="#9db6aa", highlightthickness=0)
        results_rim.pack(fill="both", expand=True)
        results_pad = tk.Frame(results_rim, bg="#9db6aa")
        results_pad.pack(fill="both", expand=True, padx=1, pady=1)

        self.results = tk.Text(
            results_pad,
            width=42,
            height=14,
            wrap="word",
            relief="flat",
            highlightthickness=0,
            borderwidth=0,
            background="#f8fafc",
            foreground="#0f172a",
            insertbackground="#0f172a",
            font=(ui_family, 11),
            padx=14,
            pady=12,
        )
        self.results.pack(fill="both", expand=True, padx=2, pady=2)
        # Margins so text never sits flush against the widget border.
        self.results.tag_configure("h1", font=(ui_family, 11, "bold"), foreground="#0d5a32", lmargin1=6, lmargin2=6, rmargin=6, spacing1=7)
        self.results.tag_configure("h1_inline", font=(ui_family, 10, "bold"), lmargin1=6, lmargin2=6, rmargin=6, spacing1=6)
        self.results.tag_configure("kv", font=(ui_family, 11), lmargin1=6, lmargin2=6, rmargin=6)
        self.results.tag_configure("big", font=(ui_family, 18, "bold"), foreground="#064e3b", lmargin1=6, lmargin2=6, rmargin=6, spacing1=5)
        self.results.tag_configure("formula", font=(ui_family, 9, "italic"), foreground="#475569", lmargin1=6, lmargin2=6, rmargin=6)
        self.results.tag_configure("muted", font=(ui_family, 10), foreground="#64748b", lmargin1=6, lmargin2=6, rmargin=6)
        self.results.tag_configure("warn", font=(ui_family, 10), foreground="#b45309", lmargin1=6, lmargin2=6, rmargin=6)
        self.results.tag_configure("ok", font=(ui_family, 10), foreground="#0f766e", lmargin1=6, lmargin2=6, rmargin=6)
        self.results.tag_configure("status", font=(ui_family, 10, "bold"), foreground="#334155", lmargin1=6, lmargin2=6, rmargin=6, spacing3=8)
        self.results.tag_configure("breakdown", font=(ui_family, 9), foreground="#475569", lmargin1=6, lmargin2=6, rmargin=6, spacing3=10)
        self.results.tag_configure("model_v", font=(ui_family, 9), foreground="#475569", lmargin1=6, lmargin2=6, rmargin=6)
        self.results.tag_configure("model_sub", font=(ui_family, 7), foreground="#475569", offset=-3)
        self.results.tag_configure(
            "intro",
            font=(ui_family, 10),
            foreground="#64748b",
            lmargin1=8,
            lmargin2=8,
            rmargin=8,
            spacing1=4,
        )
        self.results.configure(state="disabled")

        # Right: scrollable schematic column + help (vertical + horizontal scroll; wide figures).
        right_title_bar = ttk.Frame(right, style="CardTitleBar.TFrame")
        ttk.Label(right_title_bar, text="Physical meaning of input parameters", style="CardTitle.TLabel").pack(
            side="left", padx=(16, 12), pady=(10, 8)
        )
        right_card = ttk.Labelframe(right, labelwidget=right_title_bar, padding=(18, 14, 20, 18))
        right_card.pack(fill="both", expand=True)
        right_card.rowconfigure(0, weight=1)
        right_card.columnconfigure(0, weight=1)

        scroll_wrap = ttk.Frame(right_card)
        scroll_wrap.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        scroll_wrap.rowconfigure(0, weight=1)
        scroll_wrap.columnconfigure(0, weight=1)

        self._right_schematic_canvas = tk.Canvas(scroll_wrap, highlightthickness=0, bg="#ffffff", bd=0)
        right_vsb = ttk.Scrollbar(scroll_wrap, orient="vertical", command=self._right_schematic_canvas.yview)
        right_hsb = ttk.Scrollbar(scroll_wrap, orient="horizontal", command=self._right_schematic_canvas.xview)
        self._right_schematic_canvas.configure(
            yscrollcommand=right_vsb.set,
            xscrollcommand=right_hsb.set,
        )
        self._right_schematic_canvas.grid(row=0, column=0, sticky="nsew")
        right_vsb.grid(row=0, column=1, sticky="ns")
        right_hsb.grid(row=1, column=0, sticky="ew")

        self.meaning_images_frame = ttk.Frame(self._right_schematic_canvas, style="SchematicSlot.TFrame")
        self._right_canvas_window = self._right_schematic_canvas.create_window(
            (6, 0), window=self.meaning_images_frame, anchor="nw"
        )
        self._extended_marker: tk.Widget | None = None

        self.meaning_images_frame.bind("<Configure>", lambda _e: self._sync_right_schematic_canvas())
        self._right_schematic_canvas.bind("<Configure>", self._sync_right_schematic_canvas)

        def _right_canvas_mousewheel(event: object) -> str | None:
            delta = int(getattr(event, "delta", 0))
            self._right_schematic_canvas.yview_scroll(int(-1 * (delta / 120)), "units")
            return "break"

        def _right_canvas_shift_mousewheel(event: object) -> str | None:
            delta = int(getattr(event, "delta", 0))
            self._right_schematic_canvas.xview_scroll(int(-1 * (delta / 120)), "units")
            return "break"

        def _bind_right_canvas_scroll(_e: object | None = None) -> None:
            self._right_schematic_canvas.bind_all("<MouseWheel>", _right_canvas_mousewheel)
            self._right_schematic_canvas.bind_all("<Shift-MouseWheel>", _right_canvas_shift_mousewheel)

        def _unbind_right_canvas_scroll(_e: object | None = None) -> None:
            self._right_schematic_canvas.unbind_all("<MouseWheel>")
            self._right_schematic_canvas.unbind_all("<Shift-MouseWheel>")

        self._right_schematic_canvas.bind("<Enter>", lambda _e: _bind_right_canvas_scroll())
        self._right_schematic_canvas.bind("<Leave>", lambda _e: _unbind_right_canvas_scroll())

        help_outer = ttk.Frame(right_card, style="SchematicSlot.TFrame")
        help_outer.grid(row=1, column=0, sticky="ew", padx=(4, 4), pady=(8, 0))
        ttk.Label(help_outer, text="How to use this tool", style="Section.TLabel").pack(
            anchor="w", padx=(8, 8), pady=(0, 4)
        )
        eq_row = ttk.Frame(help_outer, style="SchematicSlot.TFrame")
        eq_row.pack(anchor="w", fill="x", padx=(4, 4), pady=(0, 4))
        help_notes = tk.Text(
            help_outer,
            height=5,
            wrap="word",
            relief="flat",
            highlightthickness=0,
            borderwidth=0,
            background="#ffffff",
            foreground="#475569",
            font=(ui_family, 10),
            padx=8,
            pady=0,
            cursor="arrow",
        )
        help_notes.tag_configure("note", font=(ui_family, 10), foreground="#475569")
        help_notes.tag_configure("math_v", font=(ui_family, 10), foreground="#475569")
        help_notes.tag_configure("math_sub", font=(ui_family, 7), foreground="#475569", offset=-2)

        def insert_model_symbol(suffix: str) -> None:
            help_notes.insert(tk.END, "V", ("math_v",))
            help_notes.insert(tk.END, suffix, ("math_sub",))

        def insert_model_list(suffixes: list[str], *, joiner: str = ", ", final_joiner: str = ", and ") -> None:
            for idx, suffix in enumerate(suffixes):
                if idx:
                    help_notes.insert(tk.END, final_joiner if idx == len(suffixes) - 1 else joiner, ("note",))
                insert_model_symbol(suffix)

        help_notes.insert(tk.END, "• U.Ensemble = Universal: weighted combination of ", ("note",))
        insert_model_list(["ET", "RF", "LR", "XG"])
        help_notes.insert(tk.END, "; computed from the five core inputs.\n", ("note",))
        help_notes.insert(tk.END, "• P.Ensemble = Primary: weighted combination of ", ("note",))
        insert_model_list(["ET", "LR", "XG"])
        help_notes.insert(tk.END, "; shown only when all eight inputs are provided.\n", ("note",))
        help_notes.insert(tk.END, "• ", ("note",))
        insert_model_list(["ET", "RF", "LR", "XG"], joiner="/", final_joiner="/")
        help_notes.insert(
            tk.END,
            " are predictions from Extra Trees, Random Forest, linear regression, and XGBoost.\n"
            "• Copy sends the current prediction summary to the clipboard.\n"
            "• Range status compares inputs with the study database used for training.\n"
            "• In 5-input mode, R/rf/E are filled using stable defaults from metadata.json.\n",
            ("note",),
        )
        help_notes.configure(state="disabled", takefocus=False)
        help_notes.pack(anchor="w", fill="x", padx=(4, 12), pady=(4, 0))

        self._on_mode_change()
        self._show_results_intro()

    def _show_results_intro(self) -> None:
        segs: list[tuple[str, object]] = [
            ("intro", "Capacities (kN) appear here after you click Predict Vu.\n\n"),
        ]
        segs.extend(self._results_univ_segments())
        segs.append(("muted", "Waiting for prediction\n\n"))
        segs.extend(self._results_prim_segments())
        segs.extend([
            ("muted", "Shown only in 8-input mode\n"),
        ])
        self._set_results(segs)

    def _sync_right_schematic_canvas(self, _event: object | None = None) -> None:
        if not hasattr(self, "_right_schematic_canvas") or not hasattr(self, "_right_canvas_window"):
            return
        canvas = self._right_schematic_canvas
        inner = self.meaning_images_frame
        try:
            cw = int(canvas.winfo_width())
        except tk.TclError:
            return
        if cw < 2:
            return
        inner.update_idletasks()
        try:
            req_w = int(inner.winfo_reqwidth())
        except tk.TclError:
            req_w = cw
        use_w = max(cw, req_w)
        try:
            canvas.itemconfigure(self._right_canvas_window, width=use_w)
        except tk.TclError:
            return
        bbox = canvas.bbox("all")
        if bbox is not None:
            canvas.configure(scrollregion=bbox)

    def _debounced_refresh_banner(self, event: object | None = None) -> None:
        if self._banner_pil is None or self._banner_label is None or self._banner_outer is None:
            return
        if event is not None and getattr(event, "widget", None) is not self._banner_outer:
            return
        if self._banner_job is not None:
            try:
                self.after_cancel(self._banner_job)
            except tk.TclError:
                pass
        self._banner_job = self.after(120, self._refresh_banner_photo)

    def _refresh_banner_photo(self) -> None:
        self._banner_job = None
        if self._banner_pil is None or self._banner_label is None or Image is None or ImageTk is None:
            return
        outer = self._banner_outer
        if outer is None:
            return
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:
            resample = Image.LANCZOS  # type: ignore[attr-defined]
        # Fixed strip height; center-crop so the strip is filled (no large empty letterbox).
        max_h = 108
        w_avail = max(int(outer.winfo_width()), 120)
        if self._banner_last_w > 0 and abs(w_avail - self._banner_last_w) < 3:
            return
        self._banner_last_w = w_avail
        ow, oh = self._banner_pil.size
        if ow < 1 or oh < 1:
            return
        scale = max(w_avail / ow, max_h / oh)
        rw = max(1, int(ow * scale))
        rh = max(1, int(oh * scale))
        resized = self._banner_pil.resize((rw, rh), resample)
        cx = max(0, (rw - w_avail) // 2)
        cy = max(0, (rh - max_h) // 2)
        cropped = resized.crop((cx, cy, min(cx + w_avail, rw), min(cy + max_h, rh)))
        if cropped.size != (w_avail, max_h):
            cropped = cropped.resize((w_avail, max_h), resample)
        self._banner_photo = ImageTk.PhotoImage(cropped)
        self._banner_label.configure(image=self._banner_photo)

    def _gui_asset_candidates(self, stem: str) -> list[Path]:
        exts = (".png", ".jpg", ".jpeg", ".webp")
        asset_dirs = [
            self.base_dir / "gui_assets",
            self.base_dir / "_internal" / "gui_assets",
            self.base_dir.parent / "gui_assets",
            self.base_dir.parent / "_internal" / "gui_assets",
        ]
        out: list[Path] = []
        for asset_dir in asset_dirs:
            for ext in exts:
                out.append(asset_dir / f"{stem}{ext}")
        return out

    def _first_gui_asset(self, stem: str) -> Path | None:
        return first_existing(self._gui_asset_candidates(stem))

    def _photo_from_path(self, img_path: Path, max_w: int, max_h: int) -> object | None:
        if Image is None or ImageTk is None:
            return None
        try:
            pil = Image.open(img_path).convert("RGBA")
            pil.thumbnail((max_w, max_h))
            ph = ImageTk.PhotoImage(pil)
            self._schematic_photos.append(ph)
            return ph
        except Exception:
            return None

    def _refresh_right_panel_schematics(self) -> None:
        self._extended_marker = None
        for w in self.meaning_images_frame.winfo_children():
            w.destroy()
        self._schematic_photos.clear()

        mode = self.mode_var.get()
        legacy = self._first_gui_asset("parameter_meanings")
        core = self._first_gui_asset("parameter_meanings_core") or legacy
        extended = self._first_gui_asset("parameter_meanings_extended")

        if Image is None or ImageTk is None:
            ttk.Label(
                self.meaning_images_frame,
                text="Install Pillow to show schematic images:\n  pip install pillow",
                justify="left",
            ).pack(anchor="w")
            return

        def add_image(path: Path, max_w: int, max_h: int) -> bool:
            ph = self._photo_from_path(path, max_w, max_h)
            if ph is None:
                ttk.Label(
                    self.meaning_images_frame,
                    text=f"Could not load image:\n{path.name}",
                    foreground="#a40000",
                    justify="left",
                ).pack(anchor="w", pady=(0, 8))
                return False
            wrap = ttk.Frame(self.meaning_images_frame, relief="solid", borderwidth=1)
            wrap.pack(fill="x", padx=(10, 10), pady=(0, 10))
            ttk.Label(wrap, image=ph, background="#ffffff").pack(padx=8, pady=8)
            return True

        if core is None and extended is None:
            ttk.Label(
                self.meaning_images_frame,
                text=(
                    "No schematic found.\n\n"
                    "Add in gui_assets/ (or _internal/gui_assets/ when packaged):\n"
                    "  • parameter_meanings_core — N, σn, fcu, Ak, Asm (Universal ensemble inputs)\n"
                    "  • parameter_meanings_extended — R, rf, E (Primary ensemble extension)\n"
                    "  • parameter_meanings — single legacy figure if you use one file only\n\n"
                    "Extensions: .png, .jpg, .jpeg, .webp."
                ),
                justify="left",
            ).pack(anchor="w")
            return

        # Show both figures whenever files exist (5-input mode still shows extended with a note).
        both = core is not None and extended is not None
        core_cap_h = 225 if both else 360
        ext_cap_h = 185 if both else 320
        core_max_w = 610
        ext_max_w = 500

        if core is not None:
            ttk.Label(
                self.meaning_images_frame,
                text="Universal ensemble — core inputs: N, σn, fcu, Ak, Asm",
                style="Section.TLabel",
                wraplength=540,
                justify="left",
            ).pack(anchor="w", padx=(10, 10), pady=(0, 6))
            add_image(core, core_max_w, core_cap_h)

        if extended is not None:
            sep = ttk.Separator(self.meaning_images_frame, orient="horizontal")
            self._extended_marker = sep
            sep.pack(fill="x", padx=(8, 8), pady=(6, 8))
            ext_lines = "Primary ensemble — additional inputs: R, rf, E"
            if mode == "5":
                ext_lines += (
                    "\nIn 5-input mode these use metadata defaults; switch to 8-input mode to edit them."
                )
            ttk.Label(self.meaning_images_frame, text=ext_lines, style="Section.TLabel", justify="left", wraplength=540).pack(
                anchor="w", padx=(10, 10), pady=(0, 6)
            )
            add_image(extended, ext_max_w, ext_cap_h)

        if mode == "8" and self._extended_marker is not None:
            self.after_idle(self._scroll_right_pane_to_extended)
            self.after(60, self._sync_right_schematic_canvas)
        else:
            self.after_idle(self._scroll_right_pane_to_top)
            self.after(60, self._sync_right_schematic_canvas)

    def _scroll_right_pane_to_top(self) -> None:
        canvas = getattr(self, "_right_schematic_canvas", None)
        if canvas is not None:
            try:
                canvas.yview_moveto(0)
            except tk.TclError:
                pass

    def _scroll_right_pane_to_extended(self) -> None:
        canvas = getattr(self, "_right_schematic_canvas", None)
        marker = getattr(self, "_extended_marker", None)
        inner = self.meaning_images_frame
        if canvas is None or marker is None:
            return
        try:
            if not marker.winfo_exists():
                return
        except tk.TclError:
            return
        self._sync_right_schematic_canvas()
        self.update_idletasks()
        total = float(inner.winfo_reqheight())
        view_h = float(canvas.winfo_height())
        if total <= view_h + 2:
            return
        y = float(marker.winfo_y())
        top = max(0.0, min(y - 4.0, total - view_h))
        frac = top / max(total - view_h, 1.0)
        try:
            canvas.yview_moveto(frac)
        except tk.TclError:
            pass

    def _clear_invalid(self) -> None:
        for e in self.entries.values():
            try:
                e.state(["!invalid"])
            except tk.TclError:
                # Some themes/platforms may not support the invalid state; ignore safely.
                pass

    def _mark_invalid(self, keys: list[str]) -> None:
        for k in keys:
            try:
                self.entries[k].state(["invalid"])
            except tk.TclError:
                pass

    def _set_results(self, lines: list[tuple[str, object]]) -> None:
        self.results.configure(state="normal")
        self.results.delete("1.0", tk.END)
        plain_parts: list[str] = []
        for tag, payload in lines:
            if tag == "copy_only":
                plain_parts.append(str(payload))
            elif tag == "img":
                self.results.image_create(tk.END, image=payload, padx=4, pady=3)
                self.results.insert(tk.END, "\n")
            elif tag == "rich":
                for rich_tag, rich_text in payload:
                    self.results.insert(tk.END, rich_text, (rich_tag,))
                    plain_parts.append(rich_text)
            else:
                self.results.insert(tk.END, str(payload), (tag,))
                plain_parts.append(str(payload))
        self.results.configure(state="disabled")
        self._last_result_text = "".join(plain_parts).strip()

    def _copy_results(self) -> None:
        text = self._last_result_text or self.results.get("1.0", tk.END).strip()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update_idletasks()

    def _load_experimental_df(self) -> pd.DataFrame:
        if self._exp_df is not None:
            return self._exp_df

        data_file = self.metadata.get("data_file")
        p = Path(data_file) if data_file else None
        if not p or not p.exists():
            p = first_existing(sorted(self.base_dir.glob("1-*.xlsx")))
        if p is None or not p.exists():
            raise FileNotFoundError("Could not locate the experimental Excel database (1-*.xlsx).")

        df = pd.read_excel(p, sheet_name="Test datebase", engine="openpyxl", header=0)
        df.columns = [str(c).strip() for c in df.columns]

        # Normalize common alternate column names used in the notebook pipeline
        rename_map = {}
        if "R=D/H" in df.columns and "R" not in df.columns:
            rename_map["R=D/H"] = "R"
        if "epoxy=1，dry=0" in df.columns and "E" not in df.columns:
            rename_map["epoxy=1，dry=0"] = "E"
        if rename_map:
            df = df.rename(columns=rename_map)

        self._exp_df = df
        return df

    def _training_ranges(self) -> dict[str, tuple[float, float]]:
        if self._feature_ranges is not None:
            return self._feature_ranges
        ranges: dict[str, tuple[float, float]] = {}
        try:
            df = self._load_experimental_df()
            for col in self.feature_cols_8:
                if col in df.columns:
                    vals = pd.to_numeric(df[col], errors="coerce").dropna()
                    if not vals.empty:
                        ranges[col] = (float(vals.min()), float(vals.max()))
        except Exception:
            ranges = {}
        self._feature_ranges = ranges
        return ranges

    def _range_status_segments(self, values: dict[str, float], active_cols: list[str]) -> list[tuple[str, object]]:
        ranges = self._training_ranges()
        if not ranges:
            return []
        outside: list[str] = []
        for col in active_cols:
            if col not in ranges:
                continue
            lo, hi = ranges[col]
            val = float(values[col])
            if val < lo or val > hi:
                outside.append(f"{col} {val:g} outside {lo:g}-{hi:g}")
        if outside:
            return [("warn", "Range check: " + "; ".join(outside) + "\n")]
        return [("ok", "Range check: within study database range\n")]

    def _range_status_text(self, values: dict[str, float], active_cols: list[str]) -> tuple[str, str]:
        ranges = self._training_ranges()
        if not ranges:
            return "Range not checked", "muted"
        outside: list[str] = []
        for col in active_cols:
            if col not in ranges:
                continue
            lo, hi = ranges[col]
            val = float(values[col])
            if val < lo or val > hi:
                outside.append(f"{col} {val:g} outside {lo:g}-{hi:g}")
        if outside:
            return "Check range: " + "; ".join(outside), "warn"
        return "Within study range", "ok"

    def _ensemble_card_segments(
        self,
        *,
        label: str,
        value: float | None,
        formula_image: object | None,
        formula_text: str,
        preds: dict[str, float] | None,
        unavailable: str | None = None,
    ) -> list[tuple[str, object]]:
        segs: list[tuple[str, object]] = [("h1", f"{label}\n")]
        if formula_image is not None:
            segs.append(("img", formula_image))
            segs.append(("copy_only", f"({formula_text})\n"))
        else:
            segs.append(("formula", f"({formula_text})\n"))
        if value is not None:
            segs.append(("big", f"{value:.3f} kN\n"))
        elif unavailable is not None:
            segs.append(("muted", f"{unavailable}\n"))
        if preds:
            segs.append(("copy_only", format_model_breakdown(preds)))
            segs.append(("rich", format_model_breakdown_rich(preds)))
        segs.append(("muted", "\n"))
        return segs

    def _random_parameters(self) -> None:
        self._clear_invalid()
        try:
            df = self._load_experimental_df()

            # Ensure required columns exist for sampling
            need = list(dict.fromkeys(self.feature_cols_8 + ["Vu"]))
            missing = [c for c in need if c not in df.columns]
            if missing:
                raise ValueError(f"Database is missing columns needed for random sampling: {missing}")

            row = df.sample(n=1, random_state=random.randint(0, 10_000_000)).iloc[0]
            for col in self.feature_cols_8:
                val = row[col]
                if pd.isna(val):
                    continue
                if isinstance(val, (int, np.integer)):
                    self.entry_vars[col].set(str(int(val)))
                else:
                    self.entry_vars[col].set(str(float(val)))

            self._on_mode_change()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Random parameters failed", str(exc))

    def _on_mode_change(self) -> None:
        mode = self.mode_var.get()
        if mode == "5":
            for col in ("R", "rf", "E"):
                self.entries[col].configure(state="disabled")
                if col == "R":
                    self.entry_vars[col].set(str(float(self.impute["R_mean"])))
                elif col == "rf":
                    self.entry_vars[col].set(str(float(self.impute["rf_mode"])))
                else:
                    self.entry_vars[col].set(str(float(self.impute["E_mode"])))
            self.mode_hint.configure(
                text=(
                    "5-input mode: N, σn, fcu, Ak, Asm are active. "
                    "R, rf, and E use stable defaults from metadata — switch to 8-input mode to edit them."
                )
            )
        else:
            for col in ("R", "rf", "E"):
                self.entries[col].configure(state="normal")
            self.mode_hint.configure(
                text=(
                    "8-input mode: all parameters are active. Both ensembles use weighted voting of base-model predictions."
                )
            )

        self._refresh_right_panel_schematics()

    def _read_float(self, key: str) -> float:
        raw = self.entry_vars[key].get().strip()
        if raw == "":
            raise ValueError(f"{key} is empty.")
        return float(raw)

    def _predict(self) -> None:
        self._clear_invalid()
        try:
            mode = self.mode_var.get()
            base = {}
            bad: list[str] = []
            for c in self.feature_cols_5:
                try:
                    base[c] = self._read_float(c)
                except Exception:
                    bad.append(c)

            if mode == "8":
                for c in ("R", "rf", "E"):
                    try:
                        base[c] = self._read_float(c)  # type: ignore[assignment]
                    except Exception:
                        bad.append(c)

            if bad:
                self._mark_invalid(sorted(set(bad)))
                raise ValueError("One or more inputs are empty or not valid numbers.")

            if mode == "5":
                values = {
                    **base,
                    "R": float(self.impute["R_mean"]),
                    "rf": float(self.impute["rf_mode"]),
                    "E": float(self.impute["E_mode"]),
                }
                x5 = np.array([[values[c] for c in self.feature_cols_5]], dtype=float)
                vu_u = weighted_prediction(self.models_5, x5, self.universal_w)
                preds_u = model_predictions(self.models_5, x5, ["ExtraTrees", "RF", "LR(OLS)", "XGBoost"])
                range_text, range_tag = self._range_status_text(values, self.feature_cols_5)

                self._set_results(
                    [
                        ("status", "5 core inputs  |  "),
                        (range_tag, range_text + "\n\n"),
                    ]
                    + self._ensemble_card_segments(
                        label="U.Ensemble",
                        value=vu_u,
                        formula_image=self._results_photo_univ,
                        formula_text=ensemble_universal_display(self.universal_w),
                        preds=preds_u,
                    )
                    + self._ensemble_card_segments(
                        label="P.Ensemble",
                        value=None,
                        formula_image=self._results_photo_prim,
                        formula_text=ensemble_primary_display(self.primary_w),
                        preds=None,
                        unavailable="Available in 8-input mode",
                    )
                )
            else:
                values = {c: float(base[c]) for c in self.feature_cols_8}
                x8 = np.array([[values[c] for c in self.feature_cols_8]], dtype=float)

                vu_u = weighted_prediction(self.models_8, x8, self.universal_w)
                preds_u = model_predictions(self.models_8, x8, ["ExtraTrees", "RF", "LR(OLS)", "XGBoost"])
                primary_models = {
                    "ExtraTrees": self.models_8["ExtraTrees"],
                    "LR(OLS)": self.models_8["LR(OLS)"],
                    "XGBoost": self.models_8["XGBoost"],
                }
                vu_p = weighted_prediction(primary_models, x8, self.primary_w)
                preds_p = model_predictions(primary_models, x8, ["ExtraTrees", "LR(OLS)", "XGBoost"])
                range_text, range_tag = self._range_status_text(values, self.feature_cols_8)

                self._set_results(
                    [
                        ("status", "8 full inputs  |  "),
                        (range_tag, range_text + "\n\n"),
                    ]
                    + self._ensemble_card_segments(
                        label="U.Ensemble",
                        value=vu_u,
                        formula_image=self._results_photo_univ,
                        formula_text=ensemble_universal_display(self.universal_w),
                        preds=preds_u,
                    )
                    + self._ensemble_card_segments(
                        label="P.Ensemble",
                        value=vu_p,
                        formula_image=self._results_photo_prim,
                        formula_text=ensemble_primary_display(self.primary_w),
                        preds=preds_p,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Prediction failed", str(exc))


def main() -> None:
    app = EnsembleGUI()
    app.mainloop()


if __name__ == "__main__":
    main()

