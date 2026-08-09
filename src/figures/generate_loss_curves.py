"""Rerun only MLP, DCN and TabNet final configurations at seed 42 and save histories.

The rerun is descriptive only. It does not replace the frozen ten-seed test results.
MLPClassifier exposes training loss and validation score, but not validation loss;
therefore MLP is plotted in a separate panel with two axes and is not presented as
directly comparable to the DCN/TabNet loss curves.
"""
from __future__ import annotations
import argparse, ast, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT/"data"; OUT=ROOT/"results/generated/training_history"; OUT.mkdir(parents=True,exist_ok=True)
FEATURES=["Jarak","Panjang","Drata","Keliling","Berat"]; SCENARIOS=["E1","E2","E3","E4"]; SEED=42

def scaler(name):
    if name == "none": return None
    return {"standard":StandardScaler(),"robust":RobustScaler(),"minmax":MinMaxScaler()}[name]

def parts(scenario):
    d=pd.read_csv(DATA/"processed/sugarcane_clean.csv")
    m=pd.read_csv(DATA/"splits/split_manifest.csv"); m=m[m.skenario.eq(scenario)][["No","subset","label"]]
    z=d.merge(m,on="No",validate="one_to_one")
    return {s:(q[FEATURES].to_numpy(float),q.label.to_numpy(int)) for s in ["train","validation"]
            for q in [z[z.subset.eq(s)]]}

def scaled(p,name):
    xtr,ytr=p["train"]; xv,yv=p["validation"]; sc=scaler(name)
    if sc is None: return xtr.astype("float32"),ytr,xv.astype("float32"),yv
    return sc.fit_transform(xtr).astype("float32"),ytr,sc.transform(xv).astype("float32"),yv

def rerun_mlp(scenario,cfg):
    random.seed(SEED); np.random.seed(SEED); xtr,ytr,xv,yv=scaled(parts(scenario),cfg.scaler)
    hidden=ast.literal_eval(str(cfg.hidden_layer_sizes))
    model=MLPClassifier(hidden_layer_sizes=hidden,activation=cfg.activation,alpha=float(cfg.alpha),
      learning_rate_init=float(cfg.learning_rate_init),max_iter=800,early_stopping=True,
      n_iter_no_change=20,validation_fraction=.10,random_state=SEED)
    model.fit(xtr,ytr)
    return pd.DataFrame({"scenario":scenario,"model":"MLP","epoch":range(1,len(model.loss_curve_)+1),
      "train_loss":model.loss_curve_,"validation_score":model.validation_scores_})

def rerun_dcn(scenario,cfg):
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Input,Dense,Dropout,Concatenate,Layer
    from tensorflow.keras.callbacks import EarlyStopping,ReduceLROnPlateau
    class CrossLayer(Layer):
        def build(self,shape):
            n=int(shape[0][-1]); self.w=self.add_weight(shape=(n,1),initializer="glorot_uniform"); self.b=self.add_weight(shape=(n,),initializer="zeros")
        def call(self,z): x0,xl=z; return x0*tf.matmul(xl,self.w)+self.b+xl
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED)
    xtr,ytr,xv,yv=scaled(parts(scenario),cfg.scaler)
    inp=Input((len(FEATURES),)); cross=inp
    for _ in range(int(cfg.cross_layers)): cross=CrossLayer()([inp,cross])
    deep=inp
    for i,u in enumerate(ast.literal_eval(str(cfg.deep_architecture))):
        deep=Dense(u,activation=cfg.activation,kernel_regularizer=tf.keras.regularizers.l2(1e-4))(deep)
        if float(cfg.dropout): deep=Dropout(float(cfg.dropout),seed=SEED+i)(deep)
    out=Dense(1,activation="sigmoid")(Concatenate()([cross,deep])); model=Model(inp,out)
    model.compile(optimizer=tf.keras.optimizers.Adam(float(cfg.learning_rate)),loss="binary_crossentropy")
    h=model.fit(xtr,ytr,validation_data=(xv,yv),epochs=100,batch_size=32,verbose=0,
      callbacks=[EarlyStopping(monitor="val_loss",patience=15,restore_best_weights=True,min_delta=1e-4),
                 ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=5,min_lr=1e-5,verbose=0)])
    return pd.DataFrame({"scenario":scenario,"model":"DCN","epoch":range(1,len(h.history["loss"])+1),
      "train_loss":h.history["loss"],"validation_loss":h.history["val_loss"]})

def rerun_tabnet(scenario,cfg):
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    xtr,ytr,xv,yv=scaled(parts(scenario),cfg.scaler)
    model=TabNetClassifier(n_d=int(cfg.n_d),n_a=int(cfg.n_a),n_steps=int(cfg.n_steps),gamma=float(cfg.gamma),
      lambda_sparse=float(cfg.lambda_sparse),optimizer_fn=torch.optim.Adam,
      optimizer_params={"lr":float(cfg.learning_rate)},mask_type=cfg.mask_type,seed=SEED,verbose=0,device_name="auto")
    model.fit(xtr,ytr,eval_set=[(xv,yv)],eval_name=["validation"],eval_metric=["logloss"],
      max_epochs=100,patience=15,batch_size=256,virtual_batch_size=128,num_workers=0,drop_last=False)
    h=model.history.history
    return pd.DataFrame({"scenario":scenario,"model":"TabNet","epoch":range(1,len(h["loss"])+1),
      "train_loss":h["loss"],"validation_loss":h["validation_logloss"]})

def plot(hist):
    """Render publication-ready histories without rerunning any model."""
    figures = ROOT / "figures/generated"
    figures.mkdir(parents=True,exist_ok=True)
    for scenario in SCENARIOS:
        fig,axes=plt.subplots(1,3,figsize=(12.6,4.15),constrained_layout=True)
        for ax,model in zip(axes,["MLP","DCN","TabNet"]):
            q=hist[(hist.scenario.eq(scenario))&(hist.model.eq(model))]
            train_line,=ax.plot(q.epoch,q.train_loss,label="Training loss",color="#0072B2",linewidth=1.8)
            if model=="MLP":
                ax2=ax.twinx()
                score_line,=ax2.plot(q.epoch,q.validation_score,label="Validation score",color="#D55E00",linewidth=1.8)
                ax2.set_ylabel("Validation score",labelpad=8)
                ax.legend([train_line,score_line],["Training loss","Validation score"],loc="best",frameon=False)
            else:
                ax.plot(q.epoch,q.validation_loss,label="Validation loss",color="#D55E00",linewidth=1.8)
                ax.legend(loc="best",frameon=False)
            ax.set_title(model,pad=8,fontweight="semibold")
            ax.set_ylabel("Loss",labelpad=8)
            ax.grid(alpha=.18,linewidth=.7)
            ax.margins(x=.02)
        fig.suptitle(f"Training histories of MLP, DCN, and TabNet — {scenario} (seed 42)",fontweight="bold",fontsize=13)
        fig.supxlabel("Epoch",fontsize=11)
        for ext in ["png","pdf","svg"]:
            destination=figures/f"figure_loss_curves_{scenario}.{ext}"
            temporary=figures/f".figure_loss_curves_{scenario}.tmp.{ext}"
            fig.savefig(temporary,dpi=600 if ext=="png" else None,
                        bbox_inches="tight",pad_inches=.12)
            os.replace(temporary,destination)
        plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description="Rerun or replot seed-42 training histories.")
    parser.add_argument("--plot-only",action="store_true",
                        help="Regenerate figures from loss_history/loss_history_seed42.csv without training models.")
    parser.add_argument("--history",type=Path,default=None,
                        help="Existing history CSV to use with --plot-only.")
    args=parser.parse_args()
    history_file=args.history if args.history is not None else OUT/"loss_history_seed42.csv"
    if args.plot_only:
        if not history_file.exists():
            raise FileNotFoundError(f"History file not found: {history_file}")
        plot(pd.read_csv(history_file))
        print(f"Regenerated E1-E4 figures from {history_file}",flush=True)
        return
    configs={m:pd.read_csv(ROOT/"configs"/f"selected_config_{m.lower()}.csv").set_index("scenario") for m in ["MLP","DCN","TabNet"]}
    rows=[]
    for s in SCENARIOS:
        print(f"{s}: MLP",flush=True); rows.append(rerun_mlp(s,configs["MLP"].loc[s]))
        print(f"{s}: DCN",flush=True); rows.append(rerun_dcn(s,configs["DCN"].loc[s]))
        print(f"{s}: TabNet",flush=True); rows.append(rerun_tabnet(s,configs["TabNet"].loc[s]))
    hist=pd.concat(rows,ignore_index=True); hist.to_csv(history_file,index=False); plot(hist)
    (OUT/"metadata.json").write_text(json.dumps({"seed":SEED,"purpose":"descriptive training-history rerun; not used to replace frozen test results"},indent=2))

if __name__=="__main__": main()
