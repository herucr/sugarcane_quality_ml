"""Recreate the frozen E1-E4 train/validation/test manifest."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/sugarcane_clean.csv"
OUTPUT = ROOT / "data/splits/split_manifest.csv"
SCENARIOS = {
    "E1": ("internode", "Label_Brix15", 15),
    "E2": ("internode", "Label_Brix16", 16),
    "E3": ("stalk", "Label_Brix15", 15),
    "E4": ("stalk", "Label_Brix16", 16),
}


def grouped_split(data: pd.DataFrame, label: str, seed: int = 42):
    y = data[label].to_numpy()
    groups = data["No_Tebu"].to_numpy()
    prevalence = y.mean()
    best = None
    outer = GroupShuffleSplit(n_splits=400, test_size=0.10, random_state=seed)
    for iteration, (trainval, test) in enumerate(outer.split(data, y, groups)):
        inner = GroupShuffleSplit(n_splits=6, test_size=0.20, random_state=seed + iteration)
        for train_rel, validation_rel in inner.split(trainval, y[trainval], groups[trainval]):
            train, validation = trainval[train_rel], trainval[validation_rel]
            parts = [train, validation, test]
            sizes = np.array([len(x) for x in parts]) / len(data)
            prev = np.array([y[x].mean() for x in parts])
            score = abs(sizes - np.array([0.72, 0.18, 0.10])).sum()
            score += 1.5 * abs(prev - prevalence).sum()
            if best is None or score < best[0]:
                best = (score, train, validation, test)
    return best[1:]


def main() -> None:
    data = pd.read_csv(DATA)
    records = []
    indices = np.arange(len(data))
    for scenario, (unit, label, threshold) in SCENARIOS.items():
        if unit == "internode":
            train, temporary = train_test_split(indices, test_size=0.28,
                stratify=data[label], random_state=42)
            validation, test = train_test_split(temporary, test_size=10 / 28,
                stratify=data[label].iloc[temporary], random_state=42)
        else:
            train, validation, test = grouped_split(data, label)
        membership = {int(i): subset for subset, values in
                      [("train", train), ("validation", validation), ("test", test)]
                      for i in values}
        for i, row in data.iterrows():
            records.append({"No": int(row.No), "Kode": int(row.Kode),
                "No_Tebu": int(row.No_Tebu), "No_Ruas": int(row.No_Ruas),
                "skenario": scenario, "unit_split": "ruas" if unit == "internode" else "tebu",
                "threshold_brix": threshold, "subset": membership[i],
                "label": int(row[label]), "split_seed": 42})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUTPUT, index=False)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
