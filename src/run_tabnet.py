from __future__ import annotations
import itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from common_experiment import *

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/processed/sugarcane_clean.csv"; MANIFEST=ROOT/"data/splits/split_manifest.csv"
OUT=ROOT/"results/generated/tabnet"; OUT.mkdir(parents=True,exist_ok=True)
MAX_EPOCHS,PATIENCE,BATCH_SIZE,VIRTUAL_BATCH_SIZE=100,15,256,128

# Grid notebook asli: 4×2×2×2×1×2×1 = 64; n_a = n_d.
GRID=list(itertools.product(["none","standard","robust","minmax"],[8,16],[3,5],[1.2,1.5],[1e-3],[.01,.02],["sparsemax"]))

def cfg_from(vals):
    sc,nd,steps,gamma,sparse,lr,mask=vals
    return {"scaler":sc,"n_d":nd,"n_a":nd,"n_steps":steps,"gamma":gamma,
            "lambda_sparse":sparse,"learning_rate":lr,"mask_type":mask}

def fit_prob(cfg,parts,seed):
    set_seed(seed,torch=torch)
    xtr,ytr,_=parts["train"]; xv,yv,_=parts["validation"]; xt,yt,_=parts["test"]
    xtr,xv,xt=transform(make_scaler(cfg["scaler"]),xtr,xv,xt)
    model=TabNetClassifier(n_d=cfg["n_d"],n_a=cfg["n_a"],n_steps=cfg["n_steps"],gamma=cfg["gamma"],
      lambda_sparse=cfg["lambda_sparse"],optimizer_fn=torch.optim.Adam,
      optimizer_params={"lr":cfg["learning_rate"]},mask_type=cfg["mask_type"],seed=seed,
      verbose=0,device_name="auto")
    model.fit(X_train=xtr,y_train=ytr,eval_set=[(xv,yv)],eval_name=["validation"],eval_metric=["logloss"],
      max_epochs=MAX_EPOCHS,patience=PATIENCE,batch_size=BATCH_SIZE,
      virtual_batch_size=VIRTUAL_BATCH_SIZE,num_workers=0,drop_last=False)
    return model.predict_proba(xv)[:,1],model.predict_proba(xt)[:,1],int(getattr(model,"best_epoch",-1))

def main():
    tune=OUT/"tuning_detail_tabnet.csv"; final=OUT/"metrics_by_seed_tabnet.csv"; predfile=OUT/"test_predictions_tabnet.csv"
    for scenario in SCENARIOS:
        parts=load_parts(DATA,MANIFEST,scenario); _,yv,_=parts["validation"]
        done=completed_keys(tune,["scenario","config_id"])
        for cid,vals in enumerate(GRID,1):
            if (scenario,cid) in done: continue
            cfg=cfg_from(vals); t=time.perf_counter(); pv,_,epoch=fit_prob(cfg,parts,42); cut=best_cutoff(yv,pv)
            append_row(tune,{"scenario":scenario,"model":"TabNet","config_id":cid,**cfg,
                **{f"val_{k}":v for k,v in cut.items()},"tuning_fit_seconds":time.perf_counter()-t,"best_epoch":epoch})
            print(f"{scenario} tuning {cid}/64",flush=True)
        td=pd.read_csv(tune); q=td[td.scenario.eq(scenario)].sort_values(
          ["val_balanced_accuracy","val_mcc","val_roc_auc","config_id"],ascending=[False,False,False,True]).iloc[0]
        cfg=cfg_from(GRID[int(q.config_id)-1]); done_seed=completed_keys(final,["scenario","seed"])
        for seed in SEEDS:
            if (scenario,seed) in done_seed: continue
            t=time.perf_counter(); pv,pt,epoch=fit_prob(cfg,parts,seed); train_s=time.perf_counter()-t
            cutoff=best_cutoff(yv,pv)["cutoff"]; xt,yt,dt=parts["test"]
            t=time.perf_counter(); met=metrics(yt,pt,cutoff); infer_s=time.perf_counter()-t
            append_row(final,{"scenario":scenario,"model":"TabNet","seed":seed,"config_id":int(q.config_id),
              "cutoff":cutoff,**met,"train_seconds":train_s,"inference_seconds":infer_s,
              "latency_ms_per_sample":infer_s/len(yt)*1000,"best_epoch":epoch})
            rows=[]
            for (_,r),p in zip(dt.iterrows(),pt): rows.append({"No":r.No,"Kode":r.Kode,"No_Tebu":r.No_Tebu,
              "No_Ruas":r.No_Ruas,"scenario":scenario,"model":"TabNet","seed":seed,"true_label":int(r.label),
              "probability":float(p),"cutoff":cutoff,"predicted_label":int(p>=cutoff)})
            pd.DataFrame(rows).to_csv(predfile,mode="a",header=not predfile.exists(),index=False)
            print(f"{scenario} final seed {seed}",flush=True)
    save_summary(final,OUT/"metrics_summary_tabnet.csv")
    write_environment(OUT/"environment_tabnet.json",pytorch=torch.__version__,device="cuda" if torch.cuda.is_available() else "cpu",
      data_sha256=sha256(DATA),manifest_sha256=sha256(MANIFEST),grid_size=len(GRID),seeds=SEEDS,
      cutoff_grid="0.10..0.90 step 0.01")

if __name__ == "__main__": main()
