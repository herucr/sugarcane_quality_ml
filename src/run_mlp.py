from __future__ import annotations

import hashlib
import itertools
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/processed/sugarcane_clean.csv"
MANIFEST_PATH = ROOT / "data/splits/split_manifest.csv"
OUT = ROOT / "results/generated/mlp"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = ["Jarak", "Panjang", "Drata", "Keliling", "Berat"]
SEEDS = [11, 22, 33, 42, 55, 66, 77, 88, 99, 111]
CUTOFFS = np.round(np.arange(0.10, 0.901, 0.01), 2)
SCENARIOS = ["E1", "E2", "E3", "E4"]

GRID = list(itertools.product(
    ["standard", "robust", "minmax"],
    [(32,), (32, 16), (64, 32)],
    ["relu", "tanh"],
    [1e-4, 1e-3],
    [0.001, 0.005, 0.01],
))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scaler(name: str):
    return {"standard": StandardScaler(), "robust": RobustScaler(), "minmax": MinMaxScaler()}[name]


def model(config: dict, seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", scaler(config["scaler"])),
        ("model", MLPClassifier(
            hidden_layer_sizes=tuple(config["hidden_layer_sizes"]),
            activation=config["activation"], alpha=config["alpha"],
            learning_rate_init=config["learning_rate_init"],
            max_iter=800, early_stopping=True, n_iter_no_change=20,
            validation_fraction=0.10, random_state=seed,
        )),
    ])


def metrics(y, prob, cutoff):
    pred = (prob >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall_sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_cutoff(y, prob):
    rows = []
    for c in CUTOFFS:
        r = metrics(y, prob, float(c)); r["cutoff"] = float(c); rows.append(r)
    # Frozen tie-breaker: balanced accuracy, MCC, ROC-AUC, cutoff closest to 0.5, lower cutoff.
    rows.sort(key=lambda r: (-r["balanced_accuracy"], -r["mcc"], -r["roc_auc"], abs(r["cutoff"]-.5), r["cutoff"]))
    return rows[0]


def load_scenario(data, manifest, scenario):
    m = manifest.loc[manifest.skenario.eq(scenario), ["No", "subset", "label"]]
    d = data.merge(m, on="No", how="inner", validate="one_to_one")
    if len(d) != len(data): raise RuntimeError(f"{scenario}: manifest incomplete")
    out = {}
    for subset in ["train", "validation", "test"]:
        q = d.loc[d.subset.eq(subset)].copy()
        out[subset] = (q[FEATURES].to_numpy(float), q.label.to_numpy(int), q)
    return out


def main():
    data = pd.read_csv(DATA_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)
    tuning, selected, by_seed, preds, timing = [], [], [], [], []
    log = []
    for scenario in SCENARIOS:
        parts = load_scenario(data, manifest, scenario)
        Xtr, ytr, _ = parts["train"]; Xv, yv, _ = parts["validation"]
        candidates = []
        for i, vals in enumerate(GRID, 1):
            cfg = dict(zip(["scaler", "hidden_layer_sizes", "activation", "alpha", "learning_rate_init"], vals))
            t0 = time.perf_counter(); pipe = model(cfg, 42); pipe.fit(Xtr, ytr); elapsed = time.perf_counter()-t0
            prob = pipe.predict_proba(Xv)[:, 1]; cut = best_cutoff(yv, prob)
            row = {"scenario": scenario, "model": "MLP", "config_id": i, **cfg, **{f"val_{k}": v for k,v in cut.items()}, "tuning_fit_seconds": elapsed, "n_iter": pipe.named_steps["model"].n_iter_}
            tuning.append(row); candidates.append(row)
        candidates.sort(key=lambda r: (-r["val_balanced_accuracy"], -r["val_mcc"], -r["val_roc_auc"], abs(r["val_cutoff"]-.5), r["config_id"]))
        win = candidates[0]
        selected.append(win.copy())
        cfg = {k: win[k] for k in ["scaler", "hidden_layer_sizes", "activation", "alpha", "learning_rate_init"]}
        for seed in SEEDS:
            t0=time.perf_counter(); pipe=model(cfg, seed); pipe.fit(Xtr,ytr); train_s=time.perf_counter()-t0
            pv=pipe.predict_proba(Xv)[:,1]; chosen=best_cutoff(yv,pv); cutoff=chosen["cutoff"]
            Xt,yt,dt=parts["test"]
            t1=time.perf_counter(); pt=pipe.predict_proba(Xt)[:,1]; infer_s=time.perf_counter()-t1
            met=metrics(yt,pt,cutoff)
            by_seed.append({"scenario":scenario,"model":"MLP","seed":seed,"cutoff":cutoff,**met,"train_seconds":train_s,"inference_seconds":infer_s,"latency_ms_per_sample":infer_s/len(yt)*1000,"n_iter":pipe.named_steps["model"].n_iter_})
            timing.append({"scenario":scenario,"model":"MLP","seed":seed,"phase":"final_fit_and_test","train_seconds":train_s,"batch_inference_seconds":infer_s,"n_test":len(yt)})
            for (_,r),p in zip(dt.iterrows(),pt):
                preds.append({"No":r.No,"Kode":r.Kode,"No_Tebu":r.No_Tebu,"No_Ruas":r.No_Ruas,"scenario":scenario,"model":"MLP","seed":seed,"true_label":int(r.label),"probability":float(p),"cutoff":cutoff,"predicted_label":int(p>=cutoff)})
        log.append(f"{scenario}: selected config {win['config_id']} val BA={win['val_balanced_accuracy']:.6f}")
        print(log[-1], flush=True)
    tuning_df=pd.DataFrame(tuning); selected_df=pd.DataFrame(selected); seed_df=pd.DataFrame(by_seed); pred_df=pd.DataFrame(preds); timing_df=pd.DataFrame(timing)
    summary=seed_df.groupby(["scenario","model"]).agg({k:["mean","std"] for k in ["accuracy","balanced_accuracy","precision","recall_sensitivity","specificity","f1","mcc","roc_auc","average_precision","train_seconds","inference_seconds","latency_ms_per_sample"]}).reset_index()
    summary.columns=["_".join(c).strip("_") for c in summary.columns]
    for name,df in [("tuning_detail_mlp",tuning_df),("selected_config_mlp",selected_df),("metrics_by_seed_mlp",seed_df),("metrics_summary_mlp",summary),("test_predictions_mlp",pred_df),("timing_mlp",timing_df)]: df.to_csv(OUT/f"{name}.csv",index=False)
    env={"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__,"data_sha256":sha256(DATA_PATH),"manifest_sha256":sha256(MANIFEST_PATH),"grid_size":len(GRID),"cutoff_grid":"0.10..0.90 step 0.01","seeds":SEEDS}
    (OUT/"environment_mlp.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    (OUT/"run_log_mlp.txt").write_text("\n".join(log)+"\n",encoding="utf-8")


if __name__ == "__main__": main()
