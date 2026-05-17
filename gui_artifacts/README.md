This folder must contain:

| File | Description |
|------|-------------|
| `metadata.json` | Feature lists, imputation defaults, ensemble weights (included in repo). |
| `models_5.joblib` | Trained base learners for 5-feature Universal path (included in the GitHub release). |
| `models_8.joblib` | Trained base learners for 8-feature paths (included in the GitHub release). |

To regenerate from the study workbook, run `export_ensemble_artifacts.py` in the repository root (requires the Excel database used in the study).
