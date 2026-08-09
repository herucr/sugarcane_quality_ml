"""Create the frozen analytical CSV from the original sugarcane observations."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/sugarcane_raw.csv"
OUTPUT = ROOT / "data/processed/sugarcane_clean.csv"
EXCLUDED = ROOT / "data/processed/excluded_by_qc.csv"

RANGES = {
    "Panjang": (2.0, 30.0),
    "Drata": (1.0, 6.0),
    "Keliling": (5.0, 16.0),
    "Berat": (0.1, 20.0),
    "Brix": (5.0, 30.0),
}


def main() -> None:
    data = pd.read_csv(RAW, dtype={"Brix": "string"})
    data = data.rename(columns={
        "No Tebu": "No_Tebu", "No Ruas": "No_Ruas", "kode": "Kode",
        "Kelas": "Kelas_Lama",
    })
    data["Brix"] = pd.to_numeric(data["Brix"].str.replace(",", ".", regex=False), errors="coerce")
    violations = pd.DataFrame(False, index=data.index, columns=RANGES)
    for column, (lower, upper) in RANGES.items():
        values = pd.to_numeric(data[column], errors="coerce")
        violations[column] = values.isna() | ~values.between(lower, upper, inclusive="both")
    data["QC_Status"] = violations.any(axis=1).map({False: "INCLUDE", True: "EXCLUDE"})
    data["QC_Variables"] = violations.apply(lambda row: ";".join(row.index[row]), axis=1)
    data["Label_Brix15"] = (data["Brix"] >= 15).astype(int)
    data["Label_Brix16"] = (data["Brix"] >= 16).astype(int)
    columns = ["No", "No_Tebu", "No_Ruas", "Kode", "Jarak", "Panjang", "Drata",
               "Keliling", "Berat", "Brix", "Kelas_Lama", "Label_Brix15",
               "Label_Brix16", "QC_Status"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.loc[data.QC_Status.eq("INCLUDE"), columns].to_csv(OUTPUT, index=False)
    data.loc[data.QC_Status.eq("EXCLUDE"), columns + ["QC_Variables"]].to_csv(EXCLUDED, index=False)
    print(f"Wrote {OUTPUT} ({(data.QC_Status == 'INCLUDE').sum()} rows)")
    print(f"Wrote {EXCLUDED} ({(data.QC_Status == 'EXCLUDE').sum()} rows)")


if __name__ == "__main__":
    main()

