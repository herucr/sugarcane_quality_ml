from pathlib import Path
import os
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results"
FIG = ROOT / "figures/generated"
FIG.mkdir(exist_ok=True)

MODELS = ["Logistic Regression", "KNN", "SVM", "Random Forest", "MLP", "DCN", "TabNet"]
SCENARIOS = ["E1", "E2", "E3", "E4"]
COLORS = {
    "Logistic Regression": "#0072B2", "KNN": "#56B4E9", "SVM": "#009E73",
    "Random Forest": "#E69F00", "MLP": "#CC79A7", "DCN": "#D55E00", "TabNet": "#6B6B6B"
}

def load_predictions():
    d = pd.read_csv(DATA / "predictions/test_predictions_7_models.csv")
    d["seed"] = pd.to_numeric(d["seed"], errors="coerce")
    return d

def representative_predictions(d):
    """One prespecified run: RF seed 0; deep models seed 42; sole deterministic run."""
    deep = {"MLP", "DCN", "TabNet"}
    deterministic = {"Logistic Regression", "KNN", "SVM"}
    return d[((d.model.isin(deep)) & d.seed.eq(42)) |
             (d.model.eq("Random Forest") & d.seed.eq(0)) |
             (d.model.isin(deterministic) & d.seed.isna())].copy()

def save_figure(fig, stem):
    for extension in ("png", "pdf", "svg"):
        destination = FIG / f"{stem}.{extension}"
        temporary = FIG / f".{stem}.tmp.{extension}"
        fig.savefig(temporary, dpi=600 if extension == "png" else None,
                    bbox_inches="tight")
        os.replace(temporary, destination)
