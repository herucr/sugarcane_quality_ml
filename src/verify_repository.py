"""Lightweight integrity checks that do not train any model."""
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    data = pd.read_csv(ROOT / "data/processed/sugarcane_clean.csv")
    manifest = pd.read_csv(ROOT / "data/splits/split_manifest.csv")
    metrics = pd.read_csv(ROOT / "results/metrics/metrics_summary_7_models.csv")
    predictions = pd.read_csv(ROOT / "results/predictions/test_predictions_7_models.csv")

    assert len(data) == 1863
    assert data.No.nunique() == 1863
    assert data.No_Tebu.nunique() == 104
    assert set(manifest.skenario) == {"E1", "E2", "E3", "E4"}
    assert len(manifest) == 4 * len(data)
    assert set(metrics.model) == {"Logistic Regression", "KNN", "SVM",
        "Random Forest", "MLP", "DCN", "TabNet"}
    assert set(predictions.scenario) == {"E1", "E2", "E3", "E4"}
    for scenario in ["E3", "E4"]:
        section = manifest[manifest.skenario.eq(scenario)]
        assert section.groupby("No_Tebu").subset.nunique().max() == 1
    print("Repository integrity checks: PASS")
    print("analytical_data_sha256:", digest(ROOT / "data/processed/sugarcane_clean.csv"))
    print("split_manifest_sha256:", digest(ROOT / "data/splits/split_manifest.csv"))


if __name__ == "__main__":
    main()
