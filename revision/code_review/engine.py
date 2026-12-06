"""Nested tuning; fit functions receive outer-training only until selection is frozen."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,matthews_corrcoef,accuracy_score,f1_score
from models import *
CUTS=np.arange(10,91)/100

def check_binary(y):
    if set(np.asarray(y))!={0,1}:raise ValueError('Both classes required')
def scores(y,z):
    y=np.asarray(y);z=np.asarray(z);check_binary(y)
    se=float(np.mean(z[y==1]==1));sp=float(np.mean(z[y==0]==0))
    return dict(ba=(se+sp)/2,sensitivity=se,specificity=sp,mcc=float(matthews_corrcoef(y,z)))
def choose_cutoff(y,p):
    y=np.asarray(y);p=np.asarray(p);check_binary(y)
    if y.shape!=p.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid probabilities')
    auc=float(roc_auc_score(y,p)); z=p[:,None]>=CUTS[None,:]
    tp=z[y==1].sum(axis=0);fp=z[y==0].sum(axis=0);fn=(y==1).sum()-tp;tn=(y==0).sum()-fp
    se=tp/(tp+fn);sp=tn/(tn+fp);den=np.sqrt((tp+fp).astype(float)*(tp+fn)*(tn+fp)*(tn+fn));mcc=np.divide(tp*tn-fp*fn,den,out=np.zeros_like(den),where=den>0)
    out=[dict(ba=float((se[j]+sp[j])/2),sensitivity=float(se[j]),specificity=float(sp[j]),mcc=float(mcc[j]),auc=auc,cutoff=float(t),cutoff_index=j+10) for j,t in enumerate(CUTS)]
    return max(out,key=rank)
def rank(s):return (s['ba'],s['mcc'],s['auc'],-abs(s['cutoff_index']-50),-s['cutoff_index'],-s.get('config_id',0))
def arrays(df,s,threshold,group):
    validate_features(s);return df[list(s)].to_numpy(float),(df.Brix.to_numpy()>=threshold).astype(int),df[group].to_numpy()
def inner_tune(train,inner,name,s,threshold=15,group='Group_ID_safe',seed=42,variant='standard',only_config=None):
    X,y,g=arrays(train,s,threshold,group);folds=train[group].map(inner)
    if folds.isna().any() or set(folds)!={1,2,3}:raise ValueError('Inner coverage failure')
    fits=[]; grid=grids(name)
    for ci,cfg in enumerate(grid,1):
        if only_config is not None and ci!=only_config:continue
        p=np.full(len(y),np.nan)
        for f in (1,2,3):
            va=np.flatnonzero(folds==f);tr=np.flatnonzero(folds!=f)
            if set(g[tr])&set(g[va]):raise ValueError('Inner leakage')
            check_binary(y[tr]);check_binary(y[va]);m=fit_model(name,cfg,s,X[tr],y[tr],g[tr],seed,variant)
            p[va]=m.predict_proba(X[va])[:,1]
        rec=choose_cutoff(y,p);rec.update(config_id=ci,config=cfg,subset=mask(s));fits.append(rec)
    if not fits:raise ValueError('Empty grid')
    return max(fits,key=rank),fits

def select_subset(records,full,margin=.02):
    eligible=[(s,r) for s,r in records.items() if full['ba']-r['ba']<=margin+1e-12 and full['sensitivity']-r['sensitivity']<=.05+1e-12 and full['specificity']-r['specificity']<=.05+1e-12]
    if not eligible:raise ValueError('No eligible subset')
    return min(eligible,key=lambda x:(len(x[0]),-x[1]['ba'],-x[1]['mcc'],mask(x[0])))[0]

def refit_predict(train,test,name,s,choice,threshold,group,seed=42,variant='standard'):
    if set(train[group])&set(test[group]) or set(train.No)&set(test.No):raise ValueError('Outer leakage')
    X,y,g=arrays(train,s,threshold,group);validate_features(s)
    m=fit_model(name,choice['config'],s,X,y,g,seed,variant)
    p=m.predict_proba(test[list(s)].to_numpy(float))[:,1]
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid outer probabilities')
    out=pd.DataFrame({'No':test.No.to_numpy(),'group':test[group].to_numpy(),'Brix':test.Brix.to_numpy(),'Jarak':test.Jarak.to_numpy(),'y':(test.Brix.to_numpy()>=threshold).astype(int),'probability':p,'pred':(p>=choice['cutoff']).astype(int),'cutoff':choice['cutoff'],'subset':mask(s),'config_id':choice['config_id']})
    if name=='LR' and s==F:coefs=m.named_steps['model'].coef_[0].tolist()
    else:coefs=None
    return out,coefs
