from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/predictions/test_predictions_7_models.csv"
SUMMARY = ROOT / "results/metrics/metrics_summary_7_models.csv"
TIMING = ROOT / "results/runtime/timing_summary.csv"
OUT = ROOT / "results/generated/statistics"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260801
N_BOOT = 20000
N_PERM = 100000


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m-rank)*p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


pred = pd.read_csv(PRED)
perf = pd.read_csv(SUMMARY)
timing = pd.read_csv(TIMING)

# Expected correctness over algorithmic seeds, one row per test observation/model.
pred["correct"] = (pred.predicted_label == pred.true_label).astype(float)
obs = (pred.groupby(["scenario","No","Kode","No_Tebu","No_Ruas","model","true_label"], dropna=False)
       .agg(expected_correct=("correct","mean"), n_seed_predictions=("correct","size"))
       .reset_index())

champions = (perf.sort_values(["scenario","rank_balanced_accuracy","model"])
             .groupby("scenario", as_index=False).first()[["scenario","model","balanced_accuracy_mean"]]
             .rename(columns={"model":"champion","balanced_accuracy_mean":"champion_ba"}))

rng = np.random.default_rng(SEED)
rows=[]
for scenario in sorted(obs.scenario.unique()):
    d=obs[obs.scenario==scenario]
    wide=d.pivot(index=["No","Kode","No_Tebu","No_Ruas","true_label"], columns="model", values="expected_correct").reset_index()
    champion=champions.loc[champions.scenario==scenario,"champion"].iloc[0]
    models=[m for m in wide.columns[5:] if m != champion]
    y=wide.true_label.to_numpy()
    n0=(y==0).sum(); n1=(y==1).sum()
    weights=np.where(y==0, 0.5/n0, 0.5/n1)
    groups=wide.No_Tebu.to_numpy()
    ug=np.unique(groups)
    group_idx=[np.flatnonzero(groups==g) for g in ug]
    for model in models:
        delta_obs=(wide[champion].to_numpy()-wide[model].to_numpy())*weights
        delta=float(delta_obs.sum())
        contrib=np.array([delta_obs[ix].sum() for ix in group_idx])
        # Cluster sign-flip permutation test; two-sided.
        if len(contrib) <= 20:
            # Exact cluster sign-flip distribution (2^G possibilities).
            codes=np.arange(2**len(contrib),dtype=np.uint32)[:,None]
            bits=(codes >> np.arange(len(contrib),dtype=np.uint32)) & 1
            signs=2.0*bits-1.0
            stats=signs@contrib
            p=float((np.abs(stats)>=abs(delta)-1e-15).mean())
            perm_reps=len(stats)
        else:
            extreme=0
            chunk=5000
            for start in range(0,N_PERM,chunk):
                k=min(chunk,N_PERM-start)
                signs=rng.choice(np.array([-1.0,1.0]), size=(k,len(contrib)))
                stats=signs@contrib
                extreme += int((np.abs(stats)>=abs(delta)-1e-15).sum())
            p=(extreme+1)/(N_PERM+1)
            perm_reps=N_PERM
        # Cluster bootstrap, resampling cane IDs with replacement and recomputing class-balanced accuracy difference.
        boots=np.empty(N_BOOT)
        for b in range(N_BOOT):
            chosen=rng.integers(0,len(group_idx),len(group_idx))
            ix=np.concatenate([group_idx[j] for j in chosen])
            yb=y[ix]
            wb=np.where(yb==0,0.5/max(1,(yb==0).sum()),0.5/max(1,(yb==1).sum()))
            boots[b]=np.sum((wide[champion].to_numpy()[ix]-wide[model].to_numpy()[ix])*wb)
        lo,hi=np.quantile(boots,[.025,.975])
        rows.append(dict(scenario=scenario,champion=champion,comparator=model,
                         delta_balanced_accuracy=delta,ci95_low=lo,ci95_high=hi,
                         p_raw=p,n_test=len(wide),n_cane=len(ug),bootstrap_reps=N_BOOT,permutation_reps=perm_reps))

pair=pd.DataFrame(rows)
pair["p_holm"]=pair.groupby("scenario")["p_raw"].transform(lambda x: holm(x.to_numpy()))
pair["significant_holm_0_05"]=pair.p_holm<0.05
pair["interpretation"]=np.select(
    [pair.significant_holm_0_05 & (pair.delta_balanced_accuracy>0), pair.significant_holm_0_05 & (pair.delta_balanced_accuracy<0)],
    ["Champion lebih baik", "Comparator lebih baik"], default="Belum ada bukti perbedaan")

# Algorithmic stability and average rank across scenarios.
stability=perf[["scenario","model","n_runs","balanced_accuracy_mean","balanced_accuracy_sd","rank_balanced_accuracy"]].copy()
stability["stability_note"]=np.where(stability.n_runs>1,
    np.where(stability.balanced_accuracy_sd<=.01,"tinggi",np.where(stability.balanced_accuracy_sd<=.02,"sedang","rendah")),
    "tidak dinilai (deterministik)")
rank_summary=(perf.groupby("model",as_index=False)
              .agg(mean_ba=("balanced_accuracy_mean","mean"),mean_rank=("rank_balanced_accuracy","mean"),best_scenarios=("rank_balanced_accuracy",lambda x:int((x==1).sum()))))
rank_summary=rank_summary.sort_values(["mean_rank","mean_ba"],ascending=[True,False])

# Merge computational medians and derive per-scenario Pareto frontier (maximize BA, minimize train and latency).
eff=perf[["scenario","model","balanced_accuracy_mean","balanced_accuracy_sd","rank_balanced_accuracy"]].merge(
    timing[["scenario","model","final_training_seconds_median","single_sample_latency_median_s_median","batch_latency_ms_per_sample_median_median"]],
    on=["scenario","model"],how="left")
eff["single_sample_latency_ms_median"]=1000*eff.single_sample_latency_median_s_median
eff["pareto_predictive_training"]=False
eff["pareto_predictive_single_latency"]=False
for sc,g in eff.groupby("scenario"):
    for idx,r in g.iterrows():
        dominated_train=((g.balanced_accuracy_mean>=r.balanced_accuracy_mean)&
                         (g.final_training_seconds_median<=r.final_training_seconds_median)&
                         ((g.balanced_accuracy_mean>r.balanced_accuracy_mean)|(g.final_training_seconds_median<r.final_training_seconds_median))).any()
        dominated_lat=((g.balanced_accuracy_mean>=r.balanced_accuracy_mean)&
                       (g.single_sample_latency_ms_median<=r.single_sample_latency_ms_median)&
                       ((g.balanced_accuracy_mean>r.balanced_accuracy_mean)|(g.single_sample_latency_ms_median<r.single_sample_latency_ms_median))).any()
        eff.loc[idx,"pareto_predictive_training"]=not dominated_train
        eff.loc[idx,"pareto_predictive_single_latency"]=not dominated_lat

# Scenario recommendation remains predictive champion; efficient alternative is fastest model within 0.01 BA.
recs=[]
for sc,g in eff.groupby("scenario"):
    top=g.balanced_accuracy_mean.max()
    champ=g.loc[g.balanced_accuracy_mean.idxmax()]
    eligible=g[g.balanced_accuracy_mean>=top-.01]
    efficient=eligible.loc[eligible.final_training_seconds_median.idxmin()]
    recs.append(dict(scenario=sc,predictive_champion=champ.model,predictive_ba=champ.balanced_accuracy_mean,
                     efficient_alternative=efficient.model,efficient_ba=efficient.balanced_accuracy_mean,
                     ba_gap=top-efficient.balanced_accuracy_mean,
                     efficient_train_seconds=efficient.final_training_seconds_median,
                     selection_rule="BA utama; alternatif efisien bila selisih BA <= 0,01"))
recs=pd.DataFrame(recs)

pair.to_csv(OUT/"paired_cluster_tests.csv",index=False)
stability.to_csv(OUT/"algorithmic_stability.csv",index=False)
rank_summary.to_csv(OUT/"overall_rank_summary.csv",index=False)
eff.to_csv(OUT/"performance_efficiency_pareto.csv",index=False)
recs.to_csv(OUT/"model_recommendations.csv",index=False)
obs.to_csv(OUT/"expected_correctness_by_sample.csv",index=False)
meta={"seed":SEED,"bootstrap_reps":N_BOOT,"permutation_reps":N_PERM,
      "test_unit":"paired test observations; clustered by No_Tebu",
      "seed_handling":"correctness averaged across seeds within each model/sample; deterministic models have one prediction",
      "primary_metric":"balanced accuracy","multiple_testing":"Holm within each scenario (6 champion comparisons)"}
(OUT/"analysis_protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
print('\nCHAMPIONS\n',champions.to_string(index=False))
print('\nPAIRWISE\n',pair.to_string(index=False))
print('\nOVERALL\n',rank_summary.to_string(index=False))
print('\nRECOMMENDATIONS\n',recs.to_string(index=False))
