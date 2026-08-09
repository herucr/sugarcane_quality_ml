from __future__ import annotations

import argparse, ast, gc, hashlib, json, os, platform, random, statistics, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/sugarcane_clean.csv"
MANIFEST = ROOT / "data/splits/split_manifest.csv"
CFG_CONV = ROOT / "configs/selected_config_conventional.csv"
CFG_MLP = ROOT / "configs/selected_config_mlp.csv"
CFG_DCN = ROOT / "configs/selected_config_dcn.csv"
CFG_TABNET = ROOT / "configs/selected_config_tabnet.csv"
OUT = ROOT / "results/generated/runtime"
FEATURES = ["Jarak", "Panjang", "Drata", "Keliling", "Berat"]
SCENARIOS = ["E1", "E2", "E3", "E4"]
MODELS = ["Logistic Regression", "KNN", "SVM", "Random Forest", "MLP", "DCN", "TabNet"]
DEEP_SEEDS = [11, 22, 33, 42, 55, 66, 77, 88, 99, 111]
BENCHMARK_SEEDS = DEEP_SEEDS
WARMUP = 5
INFERENCE_REPEATS = 100


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def append_csv(path, row):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path):
    if not Path(path).exists(): return set()
    d = pd.read_csv(path)
    return {(r.scenario, r.model, int(r.seed)) for r in d.itertuples()}


def parts(scenario):
    data = pd.read_csv(DATA); man = pd.read_csv(MANIFEST)
    q = data.merge(man.loc[man.skenario.eq(scenario), ["No", "subset", "label"]],
                   on="No", validate="one_to_one")
    if len(q) != len(data): raise RuntimeError(f"Manifest {scenario} tidak lengkap")
    return {s: (z[FEATURES].to_numpy(float), z.label.to_numpy(int))
            for s in ["train", "validation", "test"]
            for z in [q.loc[q.subset.eq(s)]]}


def scaler(name):
    if name is None or str(name).lower() in ("none", "nan"): return None
    return {"standard": StandardScaler(), "standardscaler": StandardScaler(),
            "robust": RobustScaler(), "robustscaler": RobustScaler(),
            "minmax": MinMaxScaler(), "minmaxscaler": MinMaxScaler()}[str(name).lower()]


def preprocess(name, xtr, xv, xt):
    sc = scaler(name); t0 = time.perf_counter()
    if sc is None:
        out = (xtr.astype("float32"), xv.astype("float32"), xt.astype("float32"))
    else:
        out = (sc.fit_transform(xtr).astype("float32"), sc.transform(xv).astype("float32"),
               sc.transform(xt).astype("float32"))
    return (*out, time.perf_counter() - t0)


def choose_row(df, scenario, seed=None):
    q = df.loc[df.iloc[:, 0].eq(scenario)].copy()
    if seed is not None and "seed" in q and q.seed.notna().any():
        exact = q.loc[q.seed.eq(seed)]
        if len(exact): return exact.iloc[0]
    return q.iloc[0]


def conventional(model_name, scenario, seed):
    row = choose_row(pd.read_csv(CFG_CONV), scenario, seed if model_name == "Random Forest" else None)
    row = row if row.model == model_name else pd.read_csv(CFG_CONV).query("skenario == @scenario and model == @model_name").iloc[0]
    p = json.loads(row.params_json)
    p = {k.replace("model__", ""): v for k, v in p.items()}
    if model_name == "Logistic Regression":
        return LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000, random_state=seed, **p), "standard"
    if model_name == "KNN": return KNeighborsClassifier(**p), "standard"
    if model_name == "SVM": return SVC(probability=True, cache_size=1024, random_state=seed, **p), "standard"
    return RandomForestClassifier(random_state=seed, n_jobs=-1, **p), None


def make_mlp(scenario, seed):
    r = choose_row(pd.read_csv(CFG_MLP), scenario)
    hidden = ast.literal_eval(str(r.hidden_layer_sizes))
    return MLPClassifier(hidden_layer_sizes=hidden, activation=r.activation, alpha=float(r.alpha),
        learning_rate_init=float(r.learning_rate_init), max_iter=800, early_stopping=True,
        n_iter_no_change=20, validation_fraction=.10, random_state=seed), r.scaler


def make_dcn(scenario, seed):
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import Input, Dense, Dropout, Concatenate, Layer
    from tensorflow.keras.regularizers import l2
    r = choose_row(pd.read_csv(CFG_DCN), scenario)
    class CrossLayer(Layer):
        def build(self, input_shape):
            dim = int(input_shape[0][-1]); self.w = self.add_weight(shape=(dim,1), initializer="glorot_uniform")
            self.b = self.add_weight(shape=(dim,), initializer="zeros")
        def call(self, inputs):
            x0, xl = inputs; return x0 * tf.matmul(xl, self.w) + self.b + xl
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
    inp = Input(shape=(len(FEATURES),)); cross = inp
    for _ in range(int(r.cross_layers)): cross = CrossLayer()([inp, cross])
    deep = inp
    for i, units in enumerate(ast.literal_eval(str(r.deep_architecture))):
        deep = Dense(units, activation=r.activation, kernel_regularizer=l2(1e-4))(deep)
        if float(r.dropout): deep = Dropout(float(r.dropout), seed=seed+i)(deep)
    model = Model(inp, Dense(1, activation="sigmoid")(Concatenate()([cross, deep])))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=float(r.learning_rate)), loss="binary_crossentropy")
    callbacks=[EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, min_delta=1e-4),
               ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=5, min_lr=1e-5, verbose=0)]
    return model, r.scaler, callbacks


def make_tabnet(scenario, seed):
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    r = choose_row(pd.read_csv(CFG_TABNET), scenario)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = TabNetClassifier(n_d=int(r.n_d), n_a=int(r.n_a), n_steps=int(r.n_steps), gamma=float(r.gamma),
        lambda_sparse=float(r.lambda_sparse), optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr":float(r.learning_rate)}, mask_type=r.mask_type,
        seed=seed, verbose=0, device_name="auto")
    return model, r.scaler


def predict(model_name, model, x):
    if model_name == "DCN": return model.predict(x, verbose=0).ravel()
    return model.predict_proba(x)[:, 1]


def timed_inference(model_name, model, xt):
    for _ in range(WARMUP): predict(model_name, model, xt)
    batch=[]
    for _ in range(INFERENCE_REPEATS):
        t=time.perf_counter(); predict(model_name, model, xt); batch.append(time.perf_counter()-t)
    single=[]
    for i in range(INFERENCE_REPEATS):
        x=xt[i % len(xt): i % len(xt)+1]
        t=time.perf_counter(); predict(model_name, model, x); single.append(time.perf_counter()-t)
    return batch, single


def summarize(values, prefix):
    a=np.asarray(values, float)
    return {f"{prefix}_mean_s":a.mean(), f"{prefix}_sd_s":a.std(ddof=1),
            f"{prefix}_median_s":np.median(a), f"{prefix}_q1_s":np.quantile(a,.25),
            f"{prefix}_q3_s":np.quantile(a,.75)}


def run_one(model_name, scenario, seed):
    p=parts(scenario); xtr,ytr=p["train"]; xv,yv=p["validation"]; xt,yt=p["test"]
    if model_name in MODELS[:4]: model, sc_name = conventional(model_name, scenario, seed); extra={}
    elif model_name == "MLP": model, sc_name = make_mlp(scenario, seed); extra={}
    elif model_name == "DCN": model, sc_name, callbacks = make_dcn(scenario, seed); extra={"callbacks":callbacks}
    else: model, sc_name = make_tabnet(scenario, seed); extra={}
    xtr,xv,xt,prep_s=preprocess(sc_name,xtr,xv,xt)
    t=time.perf_counter()
    if model_name == "DCN":
        hist=model.fit(xtr,ytr,validation_data=(xv,yv),epochs=100,batch_size=32,
                       callbacks=extra["callbacks"],verbose=0); epochs=len(hist.history["loss"])
    elif model_name == "TabNet":
        model.fit(X_train=xtr,y_train=ytr,eval_set=[(xv,yv)],eval_name=["validation"],eval_metric=["logloss"],
                  max_epochs=100,patience=15,batch_size=256,virtual_batch_size=128,num_workers=0,drop_last=False)
        epochs=int(getattr(model,"best_epoch",-1))
    else:
        model.fit(xtr,ytr); epochs=int(getattr(model,"n_iter_",-1) if np.isscalar(getattr(model,"n_iter_",-1)) else -1)
    train_s=time.perf_counter()-t
    batch,single=timed_inference(model_name,model,xt)
    row={"scenario":scenario,"model":model_name,"seed":seed,"n_train":len(ytr),"n_validation":len(yv),
         "n_test":len(yt),"preprocessing_seconds":prep_s,"final_training_seconds":train_s,"epochs":epochs,
         **summarize(batch,"batch_inference"),**summarize(single,"single_sample_latency")}
    row["batch_latency_ms_per_sample_median"] = row["batch_inference_median_s"] / len(yt) * 1000
    del model; gc.collect()
    return row


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS); args=ap.parse_args()
    unknown=set(args.models)-set(MODELS)
    if unknown: raise SystemExit(f"Model tidak dikenal: {unknown}")
    OUT.mkdir(parents=True,exist_ok=True); result=OUT/"timing_runs.csv"; done=done_keys(result)
    for scenario in args.scenarios:
        for model in args.models:
            for seed in BENCHMARK_SEEDS:
                if (scenario,model,seed) in done: continue
                print(f"{scenario} | {model} | seed {seed}", flush=True)
                append_csv(result, run_one(model,scenario,seed))
    d=pd.read_csv(result)
    metrics=[c for c in d if c.endswith("_seconds") or c.endswith("_median_s") or c.endswith("_mean_s") or c.endswith("_ms_per_sample_median")]
    summary=d.groupby(["scenario","model"])[metrics].agg(["mean","std","median"]).reset_index()
    summary.columns=["_".join(map(str,c)).strip("_") for c in summary.columns]
    summary.to_csv(OUT/"timing_summary.csv",index=False)
    env={"timestamp":pd.Timestamp.now(tz="UTC").isoformat(),"python":sys.version,"platform":platform.platform(),
         "processor":platform.processor(),"cpu_count":os.cpu_count(),"numpy":np.__version__,"pandas":pd.__version__,
         "scikit_learn":sklearn.__version__,"warmup":WARMUP,"inference_repeats":INFERENCE_REPEATS,
         "data_sha256":sha256(DATA),"manifest_sha256":sha256(MANIFEST)}
    try:
        import tensorflow as tf; env["tensorflow"]=tf.__version__; env["tf_gpu"]=str(tf.config.list_physical_devices("GPU"))
    except Exception as e: env["tensorflow_error"]=str(e)
    try:
        import torch; env["pytorch"]=torch.__version__; env["torch_cuda"]=torch.cuda.is_available()
    except Exception as e: env["pytorch_error"]=str(e)
    (OUT/"environment.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    print("Selesai. Kirim folder results_stage5 kepada ChatGPT.")

if __name__ == "__main__": main()
