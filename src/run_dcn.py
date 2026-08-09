from __future__ import annotations
import itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Input, Dense, Dropout, Concatenate, Layer
from tensorflow.keras.regularizers import l2
from common_experiment import *

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/sugarcane_clean.csv"
MANIFEST = ROOT / "data/splits/split_manifest.csv"
OUT = ROOT / "results/generated/dcn"; OUT.mkdir(parents=True, exist_ok=True)
MAX_EPOCHS, BATCH_SIZE, PATIENCE = 100, 32, 15

# Grid notebook asli: 3×2×2×2×2×2 = 96.
GRID = list(itertools.product(["standard", "robust", "minmax"], [1, 2],
    [(16, 8), (32, 16)], ["relu", "tanh"], [0.0, 0.1],
    [("adam", .001, 0.0), ("adam", .005, 0.0)]))

class CrossLayer(Layer):
    def build(self, input_shape):
        dim = int(input_shape[0][-1])
        self.w = self.add_weight(name="cross_weight", shape=(dim,1), initializer="glorot_uniform")
        self.b = self.add_weight(name="cross_bias", shape=(dim,), initializer="zeros")
    def call(self, inputs):
        x0, xl = inputs
        return x0 * tf.matmul(xl, self.w) + self.b + xl

def build_model(cfg, seed):
    tf.keras.backend.clear_session(); set_seed(seed, tf=tf)
    inp = Input(shape=(len(FEATURES),), name="features"); cross = inp
    for i in range(cfg["cross_layers"]): cross = CrossLayer(name=f"cross_{i+1}")([inp,cross])
    deep = inp
    for i,u in enumerate(cfg["deep_architecture"]):
        deep = Dense(u, activation=cfg["activation"], kernel_regularizer=l2(1e-4))(deep)
        if cfg["dropout"]: deep = Dropout(cfg["dropout"], seed=seed+i)(deep)
    out = Dense(1, activation="sigmoid")(Concatenate()([cross,deep]))
    model = Model(inp,out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
                  loss="binary_crossentropy")
    return model

def fit_prob(cfg, parts, seed):
    xtr,ytr,_=parts["train"]; xv,yv,_=parts["validation"]; xt,yt,_=parts["test"]
    sc=make_scaler(cfg["scaler"]); xtr,xv,xt=transform(sc,xtr,xv,xt)
    model=build_model(cfg,seed)
    callbacks=[EarlyStopping(monitor="val_loss",patience=PATIENCE,restore_best_weights=True,min_delta=1e-4),
      ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=5,min_lr=1e-5,verbose=0)]
    hist=model.fit(xtr,ytr,validation_data=(xv,yv),epochs=MAX_EPOCHS,batch_size=BATCH_SIZE,
                   callbacks=callbacks,verbose=0)
    return model.predict(xv,verbose=0).ravel(), model.predict(xt,verbose=0).ravel(), len(hist.history["loss"])

def cfg_from(vals):
    sc,cl,da,act,drop,opt=vals
    return {"scaler":sc,"cross_layers":cl,"deep_architecture":da,"activation":act,
            "dropout":drop,"optimizer":opt[0],"learning_rate":opt[1],"weight_decay":opt[2]}

def main():
    tune=OUT/"tuning_detail_dcn.csv"; final=OUT/"metrics_by_seed_dcn.csv"; predfile=OUT/"test_predictions_dcn.csv"
    for scenario in SCENARIOS:
        parts=load_parts(DATA,MANIFEST,scenario); _,yv,_=parts["validation"]
        done=completed_keys(tune,["scenario","config_id"])
        for cid,vals in enumerate(GRID,1):
            if (scenario,cid) in done: continue
            cfg=cfg_from(vals); t=time.perf_counter(); pv,_,epochs=fit_prob(cfg,parts,42)
            cut=best_cutoff(yv,pv)
            append_row(tune,{"scenario":scenario,"model":"DCN","config_id":cid,
                **{k:(json.dumps(v) if isinstance(v,tuple) else v) for k,v in cfg.items()},
                **{f"val_{k}":v for k,v in cut.items()},"tuning_fit_seconds":time.perf_counter()-t,"epochs":epochs})
            print(f"{scenario} tuning {cid}/96",flush=True)
        td=pd.read_csv(tune); q=td[td.scenario.eq(scenario)].sort_values(
            ["val_balanced_accuracy","val_mcc","val_roc_auc","config_id"],ascending=[False,False,False,True]).iloc[0]
        cfg=cfg_from(GRID[int(q.config_id)-1]); done_seed=completed_keys(final,["scenario","seed"])
        for seed in SEEDS:
            if (scenario,seed) in done_seed: continue
            t=time.perf_counter(); pv,pt,epochs=fit_prob(cfg,parts,seed); train_s=time.perf_counter()-t
            cutoff=best_cutoff(yv,pv)["cutoff"]; xt,yt,dt=parts["test"]
            t=time.perf_counter(); met=metrics(yt,pt,cutoff); infer_s=time.perf_counter()-t
            append_row(final,{"scenario":scenario,"model":"DCN","seed":seed,"config_id":int(q.config_id),
                "cutoff":cutoff,**met,"train_seconds":train_s,"inference_seconds":infer_s,
                "latency_ms_per_sample":infer_s/len(yt)*1000,"epochs":epochs})
            rows=[]
            for (_,r),p in zip(dt.iterrows(),pt): rows.append({"No":r.No,"Kode":r.Kode,"No_Tebu":r.No_Tebu,
                "No_Ruas":r.No_Ruas,"scenario":scenario,"model":"DCN","seed":seed,"true_label":int(r.label),
                "probability":float(p),"cutoff":cutoff,"predicted_label":int(p>=cutoff)})
            pd.DataFrame(rows).to_csv(predfile,mode="a",header=not predfile.exists(),index=False)
            print(f"{scenario} final seed {seed}",flush=True)
    save_summary(final,OUT/"metrics_summary_dcn.csv")
    write_environment(OUT/"environment_dcn.json",tensorflow=tf.__version__,data_sha256=sha256(DATA),
      manifest_sha256=sha256(MANIFEST),grid_size=len(GRID),seeds=SEEDS,cutoff_grid="0.10..0.90 step 0.01")

if __name__ == "__main__": main()
