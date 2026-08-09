from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/sugarcane_clean.csv"
OUT = ROOT / "results/generated/conventional"
FEATURES = ["Jarak", "Panjang", "Drata", "Keliling", "Berat"]
SCENARIOS = {
    "E1": ("ruas", "Label_Brix15", 15),
    "E2": ("ruas", "Label_Brix16", 16),
    "E3": ("tebu", "Label_Brix15", 15),
    "E4": ("tebu", "Label_Brix16", 16),
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def grouped_split(df: pd.DataFrame, label: str, seed: int = 42):
    """Choose a deterministic group-disjoint 72/18/10 split near global prevalence."""
    y = df[label].to_numpy()
    groups = df["No_Tebu"].to_numpy()
    global_p = y.mean()
    best = None
    # Candidate test partitions, then candidate validation partitions within trainval.
    outer = GroupShuffleSplit(n_splits=400, test_size=0.10, random_state=seed)
    for k, (tv_idx, test_idx) in enumerate(outer.split(df, y, groups)):
        y_tv, g_tv = y[tv_idx], groups[tv_idx]
        inner = GroupShuffleSplit(n_splits=6, test_size=0.20, random_state=seed + k)
        for tr_rel, va_rel in inner.split(tv_idx, y_tv, g_tv):
            train_idx, val_idx = tv_idx[tr_rel], tv_idx[va_rel]
            parts = [train_idx, val_idx, test_idx]
            sizes = np.array([len(x) for x in parts]) / len(df)
            prev = np.array([y[x].mean() for x in parts])
            # Prioritize ratio closeness while strongly discouraging prevalence drift.
            score = np.abs(sizes - np.array([0.72, 0.18, 0.10])).sum()
            score += 1.5 * np.abs(prev - global_p).sum()
            if best is None or score < best[0]:
                best = (score, train_idx, val_idx, test_idx)
    return best[1], best[2], best[3]


def make_splits(df: pd.DataFrame):
    manifests = []
    split_indices = {}
    for sc, (unit, label, threshold) in SCENARIOS.items():
        y = df[label]
        idx = np.arange(len(df))
        if unit == "ruas":
            train_idx, temp_idx = train_test_split(
                idx, test_size=0.28, stratify=y, random_state=42
            )
            # 18/28 of total goes to validation, 10/28 to test.
            val_idx, test_idx = train_test_split(
                temp_idx, test_size=10/28, stratify=y.iloc[temp_idx], random_state=42
            )
        else:
            train_idx, val_idx, test_idx = grouped_split(df, label, 42)
        split_indices[sc] = {"train": train_idx, "validation": val_idx, "test": test_idx}
        subset_by_idx = {}
        for subset, arr in split_indices[sc].items():
            subset_by_idx.update({int(i): subset for i in arr})
        for i, row in df.iterrows():
            manifests.append({
                "No": int(row.No), "Kode": int(row.Kode), "No_Tebu": int(row.No_Tebu),
                "No_Ruas": int(row.No_Ruas), "skenario": sc,
                "unit_split": unit, "threshold_brix": threshold,
                "subset": subset_by_idx[i], "label": int(row[label]), "split_seed": 42,
            })
    return split_indices, pd.DataFrame(manifests)


def metric_values(y_true, prob, cutoff):
    pred = (prob >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "sensitivity": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "average_precision": average_precision_score(y_true, prob),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def best_cutoff(y, prob):
    choices = []
    for c in np.round(np.arange(0.10, 0.901, 0.01), 2):
        m = metric_values(y, prob, c)
        choices.append((m["balanced_accuracy"], -abs(c - 0.5), -c, c, m))
    return max(choices, key=lambda z: z[:3])[3:]


def model_specs():
    return {
        "Logistic Regression": {
            "pipeline": lambda seed: Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000,
                                             random_state=seed)),
            ]),
            "grid": {"model__C": [0.01, 0.1, 1, 10, 100],
                     "model__class_weight": [None, "balanced"]},
            "seeds": [None],
        },
        "KNN": {
            "pipeline": lambda seed: Pipeline([
                ("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
            "grid": {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                     "model__weights": ["uniform", "distance"], "model__p": [1, 2]},
            "seeds": [None],
        },
        "SVM": {
            "pipeline": lambda seed: Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(probability=True, cache_size=1024, random_state=seed)),
            ]),
            "grid": ([{"model__kernel": ["linear"], "model__C": [0.1, 1, 10, 100],
                       "model__class_weight": [None, "balanced"]}] +
                     [{"model__kernel": ["rbf"], "model__C": [0.1, 1, 10, 100],
                       "model__gamma": ["scale", 0.01, 0.1, 1],
                       "model__class_weight": [None, "balanced"]}]),
            "seeds": [None],
        },
        "Random Forest": {
            "pipeline": lambda seed: RandomForestClassifier(random_state=seed, n_jobs=1),
            "grid": {"n_estimators": [300, 500], "max_depth": [None, 5, 10, 20],
                     "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.5],
                     "class_weight": [None, "balanced"]},
            "seeds": list(range(10)),
        },
    }


def clean_params(params):
    return {k: v for k, v in params.items()}


def select_config(spec, Xtr, ytr, Xv, yv):
    best = None
    tuning_rows = []
    start_all = time.perf_counter()
    grids = spec["grid"] if isinstance(spec["grid"], list) else [spec["grid"]]
    for grid in grids:
        for params in ParameterGrid(grid):
            est = spec["pipeline"](42)
            est.set_params(**params)
            t0 = time.perf_counter(); est.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
            prob = est.predict_proba(Xv)[:, 1]
            cutoff, vm = best_cutoff(yv, prob)
            row = {"params": clean_params(params), "cutoff": cutoff, "fit_s": fit_s, **vm}
            tuning_rows.append(row)
            rank = (vm["balanced_accuracy"], vm["mcc"], vm["roc_auc"],
                    -len(json.dumps(row["params"], sort_keys=True)))
            if best is None or rank > best[0]:
                best = (rank, row)
    return best[1], time.perf_counter() - start_all, tuning_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    if df[FEATURES + ["Label_Brix15", "Label_Brix16"]].isna().any().any():
        raise RuntimeError("Missing value ditemukan; eksperimen dihentikan sesuai protokol.")
    splits, manifest = make_splits(df)
    manifest.to_csv(OUT / "split_manifest.csv", index=False)

    # Integrity checks for manifests.
    checks = []
    for sc, (unit, label, threshold) in SCENARIOS.items():
        sm = manifest[manifest.skenario == sc]
        overlap = 0
        if unit == "tebu":
            overlap = int((sm.groupby("No_Tebu").subset.nunique() > 1).sum())
        for subset in ["train", "validation", "test"]:
            z = sm[sm.subset == subset]
            checks.append({"skenario": sc, "subset": subset, "n": len(z),
                           "proporsi": len(z)/len(df), "positif": int(z.label.sum()),
                           "negatif": int(len(z)-z.label.sum()), "prevalensi_positif": z.label.mean(),
                           "group_overlap_count": overlap})
    pd.DataFrame(checks).to_csv(OUT / "split_summary.csv", index=False)

    metrics_rows, pred_rows, timing_rows, config_rows, tuning_detail = [], [], [], [], []
    logs = []
    for sc, (unit, label, threshold) in SCENARIOS.items():
        inds = splits[sc]
        X = df[FEATURES].to_numpy(); y = df[label].to_numpy()
        Xtr, ytr = X[inds["train"]], y[inds["train"]]
        Xv, yv = X[inds["validation"]], y[inds["validation"]]
        Xt, yt = X[inds["test"]], y[inds["test"]]
        for model_name, spec in model_specs().items():
            started = datetime.now(timezone.utc).isoformat()
            selected, tuning_s, detail = select_config(spec, Xtr, ytr, Xv, yv)
            params = selected["params"]
            for r in detail:
                tuning_detail.append({"skenario": sc, "model": model_name,
                                      "params_json": json.dumps(r["params"], sort_keys=True),
                                      "cutoff": r["cutoff"], "fit_s": r["fit_s"],
                                      "validation_balanced_accuracy": r["balanced_accuracy"],
                                      "validation_mcc": r["mcc"], "validation_roc_auc": r["roc_auc"]})
            for seed in spec["seeds"]:
                est = spec["pipeline"](42 if seed is None else seed)
                est.set_params(**params)
                t0 = time.perf_counter(); est.fit(Xtr, ytr); train_s = time.perf_counter() - t0
                val_prob = est.predict_proba(Xv)[:, 1]
                cutoff, val_metrics = best_cutoff(yv, val_prob)
                # Warmup and repeated batch inference timing.
                for _ in range(10): est.predict_proba(Xt)
                times = []
                test_prob = None
                for _ in range(100):
                    t0 = time.perf_counter(); test_prob = est.predict_proba(Xt)[:, 1]
                    times.append((time.perf_counter() - t0) * 1000)
                test_metrics = metric_values(yt, test_prob, cutoff)
                seed_value = "NA" if seed is None else seed
                metrics_rows.append({"skenario": sc, "unit_split": unit,
                    "threshold_brix": threshold, "model": model_name, "seed": seed_value,
                    "cutoff": cutoff, **test_metrics})
                q1, med, q3 = np.percentile(times, [25, 50, 75])
                timing_rows.append({"skenario": sc, "model": model_name, "seed": seed_value,
                    "tuning_s": tuning_s, "final_training_s": train_s,
                    "inference_median_ms": med, "inference_iqr_ms": q3-q1,
                    "latency_ms_per_sample": med/len(Xt), "test_n": len(Xt),
                    "warmup": 10, "repetitions": 100})
                for local_i, global_i in enumerate(inds["test"]):
                    pred_rows.append({"No": int(df.iloc[global_i].No), "Kode": int(df.iloc[global_i].Kode),
                        "No_Tebu": int(df.iloc[global_i].No_Tebu), "No_Ruas": int(df.iloc[global_i].No_Ruas),
                        "model": model_name, "skenario": sc, "seed": seed_value,
                        "y_true": int(yt[local_i]), "probability": float(test_prob[local_i]),
                        "cutoff": cutoff, "y_pred": int(test_prob[local_i] >= cutoff)})
                config_rows.append({"skenario": sc, "model": model_name, "seed": seed_value,
                    "preprocessing": "StandardScaler" if model_name != "Random Forest" else "None",
                    "params_json": json.dumps(params, sort_keys=True), "cutoff": cutoff,
                    "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "validation_mcc": val_metrics["mcc"], "validation_roc_auc": val_metrics["roc_auc"]})
            logs.append(f"{started} | SUCCESS | {sc} | {model_name} | tuning_s={tuning_s:.3f}")
            print(logs[-1], flush=True)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(OUT / "metrics_by_seed.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(OUT / "test_predictions.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(OUT / "timing.csv", index=False)
    pd.DataFrame(config_rows).to_csv(OUT / "selected_config.csv", index=False)
    pd.DataFrame(tuning_detail).to_csv(OUT / "tuning_detail.csv", index=False)
    summary = metrics.groupby(["skenario", "unit_split", "threshold_brix", "model"], as_index=False).agg(
        n_runs=("balanced_accuracy", "size"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"),
        roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
        average_precision_mean=("average_precision", "mean"),
        accuracy_mean=("accuracy", "mean"), precision_mean=("precision", "mean"),
        sensitivity_mean=("sensitivity", "mean"), specificity_mean=("specificity", "mean"),
        f1_mean=("f1", "mean"), cutoff_mean=("cutoff", "mean"),
    ).fillna(0)
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
        "processor": platform.processor(), "python": sys.version, "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "logical_cpu": os.cpu_count(), "thread_config": {k: os.environ.get(k) for k in
            ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]},
        "dataset_path": str(DATA.relative_to(ROOT)), "dataset_sha256": file_sha256(DATA),
        "features": FEATURES, "split_seed": 42,
    }
    (OUT / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    (OUT / "selected_config.json").write_text(json.dumps(config_rows, indent=2), encoding="utf-8")
    (OUT / "run_log.txt").write_text("\n".join(logs) + "\n", encoding="utf-8")
    print(f"DONE {OUT}")


if __name__ == "__main__":
    main()
