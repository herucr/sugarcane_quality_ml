from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

FEATURES = ["Jarak", "Panjang", "Drata", "Keliling", "Berat"]
SCENARIOS = ["E1", "E2", "E3", "E4"]
SEEDS = [11, 22, 33, 42, 55, 66, 77, 88, 99, 111]
CUTOFFS = np.round(np.arange(0.10, 0.901, 0.01), 2)

def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def make_scaler(name):
    if name == "none":
        return None
    return {"standard": StandardScaler(), "robust": RobustScaler(),
            "minmax": MinMaxScaler()}[name]

def transform(scaler, xtr, xv, xt):
    if scaler is None:
        return xtr.astype("float32"), xv.astype("float32"), xt.astype("float32")
    return (scaler.fit_transform(xtr).astype("float32"),
            scaler.transform(xv).astype("float32"),
            scaler.transform(xt).astype("float32"))

def load_parts(data_path, manifest_path, scenario):
    data = pd.read_csv(data_path)
    man = pd.read_csv(manifest_path)
    m = man.loc[man.skenario.eq(scenario), ["No", "subset", "label"]]
    d = data.merge(m, on="No", how="inner", validate="one_to_one")
    if len(d) != len(data):
        raise RuntimeError(f"{scenario}: manifest tidak lengkap")
    out = {}
    for subset in ["train", "validation", "test"]:
        q = d.loc[d.subset.eq(subset)].copy()
        out[subset] = (q[FEATURES].to_numpy(float), q.label.to_numpy(int), q)
    return out

def metrics(y, prob, cutoff):
    pred = (np.asarray(prob) >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall_sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn/(tn+fp) if tn+fp else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred), "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def best_cutoff(y, prob):
    rows = []
    for c in CUTOFFS:
        r = metrics(y, prob, float(c)); r["cutoff"] = float(c); rows.append(r)
    rows.sort(key=lambda r: (-r["balanced_accuracy"], -r["mcc"],
                             -r["roc_auc"], abs(r["cutoff"]-.5), r["cutoff"]))
    return rows[0]

def append_row(path, row):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)

def completed_keys(path, columns):
    path = Path(path)
    if not path.exists(): return set()
    d = pd.read_csv(path)
    return {tuple(row[c] for c in columns) for _, row in d.iterrows()}

def save_summary(metrics_path, summary_path):
    d = pd.read_csv(metrics_path)
    cols = ["accuracy", "balanced_accuracy", "precision", "recall_sensitivity",
            "specificity", "f1", "mcc", "roc_auc", "average_precision",
            "train_seconds", "inference_seconds", "latency_ms_per_sample"]
    s = d.groupby(["scenario", "model"])[cols].agg(["mean", "std"]).reset_index()
    s.columns = ["_".join(c).strip("_") for c in s.columns]
    s.to_csv(summary_path, index=False)

def set_seed(seed, tf=None, torch=None):
    random.seed(seed); np.random.seed(seed)
    if tf is not None: tf.keras.utils.set_random_seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def write_environment(path, **items):
    Path(path).write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")
