from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/generated/sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

metrics = pd.read_csv(ROOT / "results/metrics/metrics_summary_7_models.csv")
manifest = pd.read_csv(ROOT / "data/splits/split_manifest.csv")
data = pd.read_csv(ROOT / "data/processed/sugarcane_clean.csv")

ba = metrics.pivot(index="model", columns="scenario", values="balanced_accuracy_mean")
ba["delta_threshold_ruas_E2_minus_E1"] = ba["E2"] - ba["E1"]
ba["delta_threshold_tebu_E4_minus_E3"] = ba["E4"] - ba["E3"]
ba["delta_grouping_brix15_E3_minus_E1"] = ba["E3"] - ba["E1"]
ba["delta_grouping_brix16_E4_minus_E2"] = ba["E4"] - ba["E2"]
ba.reset_index().to_csv(OUT / "sensitivity_balanced_accuracy.csv", index=False)

split = (
    manifest.groupby(["skenario", "unit_split", "threshold_brix", "subset", "label"])
    .size().rename("n_observations").reset_index()
)
tebu = (
    manifest.groupby(["skenario", "subset"])["No_Tebu"]
    .nunique().rename("n_unique_tebu").reset_index()
)
split.merge(tebu, on=["skenario", "subset"]).to_csv(OUT / "split_and_class_structure.csv", index=False)

piv = manifest.pivot(index="No", columns="skenario", values="subset")
pairs = [("E1", "E2"), ("E3", "E4"), ("E1", "E3"), ("E2", "E4")]
overlap = pd.DataFrame([
    {"scenario_a": a, "scenario_b": b, "same_subset_fraction": (piv[a] == piv[b]).mean()}
    for a, b in pairs
])
overlap.to_csv(OUT / "scenario_assignment_overlap.csv", index=False)

near = ((data["Brix"] >= 15) & (data["Brix"] < 16)).sum()
summary = pd.DataFrame([
    {"indicator": "Observations", "value": len(data)},
    {"indicator": "Unique sugarcane stalks", "value": data["No_Tebu"].nunique()},
    {"indicator": "Observations relabeled between thresholds 15 and 16", "value": int(near)},
    {"indicator": "Fraction relabeled between thresholds 15 and 16", "value": near / len(data)},
    {"indicator": "Mean BA E1", "value": metrics.query("scenario == 'E1'")["balanced_accuracy_mean"].mean()},
    {"indicator": "Mean BA E2", "value": metrics.query("scenario == 'E2'")["balanced_accuracy_mean"].mean()},
    {"indicator": "Mean BA E3", "value": metrics.query("scenario == 'E3'")["balanced_accuracy_mean"].mean()},
    {"indicator": "Mean BA E4", "value": metrics.query("scenario == 'E4'")["balanced_accuracy_mean"].mean()},
])
summary.to_csv(OUT / "stage9_summary_indicators.csv", index=False)

print("Stage 9 outputs written to", OUT)
