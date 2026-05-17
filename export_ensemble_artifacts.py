from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


# Manuscript is source of truth.
PRIMARY_WEIGHTS = {
    "ExtraTrees": 0.7815,
    "LR(OLS)": 0.2079,
    "XGBoost": 0.0106,
}
UNIVERSAL_WEIGHTS = {
    "ExtraTrees": 0.6066,
    "RF": 0.0363,
    "LR(OLS)": 0.3284,
    "XGBoost": 0.0287,
}

FEATURES_5 = ["N", "σn", "fcu", "Ak", "Asm"]
FEATURES_8 = ["N", "σn", "fcu", "R", "Ak", "Asm", "rf", "E"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ensemble GUI artifacts.")
    parser.add_argument(
        "--data-file",
        type=str,
        default=None,
        help="Path to 1-初始数据库.xlsx (optional, auto-detected if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="gui_artifacts",
        help="Directory to save models + metadata.",
    )
    return parser.parse_args()


def detect_data_file(explicit_path: str | None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Data file not found: {p}")
        return p

    candidates = sorted(Path(".").glob("1-*.xlsx"))
    if not candidates:
        candidates = sorted(Path("..").glob("1-*.xlsx"))
    if not candidates:
        raise FileNotFoundError("Could not auto-detect data file matching 1-*.xlsx in this folder or its parent")
    return candidates[0]


def load_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_test_full = pd.read_excel(path, sheet_name="Test datebase", engine="openpyxl", header=0)
    df_fem = pd.read_excel(path, sheet_name="FEM datebase", engine="openpyxl", header=0)
    df_test_full.columns = [str(c).strip() for c in df_test_full.columns]
    df_fem.columns = [str(c).strip() for c in df_fem.columns]
    return df_test_full, df_fem


def prepare_5_feature(df_test_full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    req = FEATURES_5 + ["Vu"]
    for c in req:
        if c not in df_test_full.columns:
            raise ValueError(f"Missing column in experimental data: {c}")

    clean = df_test_full.dropna(subset=req).reset_index(drop=True)
    idx = clean.index.to_numpy()
    train_idx, test_idx = train_test_split(idx, test_size=0.30, random_state=2024)
    return clean.iloc[train_idx].reset_index(drop=True), clean.iloc[test_idx].reset_index(drop=True)


def prepare_8_feature(df_test_full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df_test_full.copy()
    if "R=D/H" in df.columns and "R" not in df.columns:
        df = df.rename(columns={"R=D/H": "R"})
    if "epoxy=1，dry=0" in df.columns and "E" not in df.columns:
        df = df.rename(columns={"epoxy=1，dry=0": "E"})

    if "R" not in df.columns:
        df["R"] = 0.3
    if "rf" not in df.columns:
        df["rf"] = 0
    if "E" not in df.columns:
        df["E"] = 1

    req = FEATURES_8 + ["Vu"]
    clean = df.dropna(subset=req).reset_index(drop=True)
    idx = clean.index.to_numpy()
    train_idx, test_idx = train_test_split(idx, test_size=0.30, random_state=2024)
    return clean.iloc[train_idx].reset_index(drop=True), clean.iloc[test_idx].reset_index(drop=True)


def train_models_5(df_train: pd.DataFrame) -> dict:
    X = df_train[FEATURES_5].astype(float).values
    y = df_train["Vu"].astype(float).values
    models = {
        "ExtraTrees": ExtraTreesRegressor(n_estimators=200, max_depth=15, random_state=42),
        "RF": RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=2, random_state=42),
        "LR(OLS)": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "XGBoost": XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
    }
    for model in models.values():
        model.fit(X, y)
    return models


def train_models_8(df_train: pd.DataFrame) -> dict:
    X = df_train[FEATURES_8].astype(float).values
    y = df_train["Vu"].astype(float).values
    models = {
        "ExtraTrees": ExtraTreesRegressor(n_estimators=200, max_depth=15, random_state=42),
        "RF": RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=2, random_state=42),
        "LR(OLS)": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "XGBoost": XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
    }
    for model in models.values():
        model.fit(X, y)
    return models


def calc_imputation_constants(df_train_8: pd.DataFrame) -> dict:
    rf_mode = df_train_8["rf"].mode()
    e_mode = df_train_8["E"].mode()
    return {
        "R_mean": float(df_train_8["R"].mean()),
        "rf_mode": float(rf_mode.iloc[0] if not rf_mode.empty else 0),
        "E_mode": float(e_mode.iloc[0] if not e_mode.empty else 1),
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_file = detect_data_file(args.data_file)
    df_test_full, _ = load_data(data_file)

    df_train_5, _ = prepare_5_feature(df_test_full)
    df_train_8, _ = prepare_8_feature(df_test_full)

    models_5 = train_models_5(df_train_5)
    models_8 = train_models_8(df_train_8)

    joblib.dump(models_5, out_dir / "models_5.joblib")
    joblib.dump(models_8, out_dir / "models_8.joblib")

    metadata = {
        "data_file": str(data_file.resolve()),
        "split": {"test_size": 0.30, "random_state": 2024},
        "feature_cols_5": FEATURES_5,
        "feature_cols_8": FEATURES_8,
        "imputation_constants": calc_imputation_constants(df_train_8),
        "primary_weights_eq4": PRIMARY_WEIGHTS,
        "universal_weights_eq6": UNIVERSAL_WEIGHTS,
        "notes": "Manuscript-aligned export for GUI deployment (Primary + Universal ensembles).",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved: {out_dir / 'models_5.joblib'}")
    print(f"Saved: {out_dir / 'models_8.joblib'}")
    print(f"Saved: {out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
