"""Conditional cross-fitted statistics; no independent-fold tests."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,matthews_corrcoef,f1_score
from engine import scores
from lab import sha,readj,req,dump,load

def per_repeat(p):
    rows=[]
    for rep,g in p.groupby('repeat'):
        req(g.No.is_unique,'Duplicate OOF predictions');y=g.y.to_numpy();z=g.pred.to_numpy();s=scores(y,z)
        s.update(roc_auc=roc_auc_score(y,g.probability),ap=average_precision_score(y,g.probability),accuracy=np.mean(y==z),f1=f1_score(y,z),n=len(g),n_positive=int(y.sum()),n_negative=int((1-y).sum()),repeat=int(rep))
        g=g.assign(correct=(y==z).astype(float));rates=g.groupby(['group','y']).correct.mean();s['group_equal_sensitivity']=float(rates.xs(1,level='y').mean());s['group_equal_specificity']=float(rates.xs(0,level='y').mean());s['group_equal_ba']=(s['group_equal_sensitivity']+s['group_equal_specificity'])/2
        rows.append(s)
    return pd.DataFrame(rows)
def paired(a,b,draws=20000,seed=20261204):
    cols=['repeat','No','group','y'];j=a[cols+['pred']].merge(b[cols+['pred']],on=cols,validate='one_to_one',suffixes=('_a','_b'));req(len(j)==len(a)==len(b),'Unpaired predictions')
    j['d']=(j.pred_a==j.y).astype(float)-(j.pred_b==j.y).astype(float)
    rows=j.groupby(['No','group','y'],as_index=False).agg(d=('d','mean'),n=('repeat','size'));req(rows.n.nunique()==1,'Unequal repetitions')
    sums=rows.pivot_table(index='group',columns='y',values='d',aggfunc='sum',fill_value=0).reindex(columns=[0,1],fill_value=0).to_numpy()
    ns=rows.groupby(['group','y']).size().unstack(fill_value=0).reindex(columns=[0,1],fill_value=0).to_numpy();n=len(ns);rng=np.random.default_rng(seed);out=[];redraw=0
    while len(out)<draws:
        ix=rng.integers(0,n,size=(min(1000,draws-len(out)),n));counts=ns[ix].sum(axis=1);num=sums[ix].sum(axis=1);ok=(counts>0).all(axis=1);redraw+=int((~ok).sum());out.extend((num[ok]/counts[ok]).tolist())
    bvals=np.asarray(out);bvals=np.column_stack([bvals.mean(axis=1),bvals[:,1],bvals[:,0]]);pt=sums.sum(axis=0)/ns.sum(axis=0);points=[pt.mean(),pt[1],pt[0]]
    return {'draws':draws,'redraws':redraw,'groups':n,'conditional_only':True,'endpoints':{k:dict(point=float(points[i]),lo=float(np.quantile(bvals[:,i],.025)),hi=float(np.quantile(bvals[:,i],.975)),upper_joint=float(np.quantile(bvals[:,i],1-.05/3)),lower_joint=float(np.quantile(bvals[:,i],.05/3))) for i,k in enumerate(['ba','sensitivity','specificity'])}}
def suff(result,margin):
    e=result['endpoints'];m={'ba':margin,'sensitivity':.05,'specificity':.05}
    if all(e[k]['upper_joint']<=v for k,v in m.items()):return 'WITHIN_CANDIDATE_TOLERANCES_CONDITIONAL'
    if any(e[k]['lower_joint']>v for k,v in m.items()):return 'EVIDENCE_OF_LOSS_CONDITIONAL'
    return 'INCONCLUSIVE'
def error_table(p):
    p=p.copy();p['distance_bin']=pd.cut(abs(p.Brix-15),[-1,.5,1,2,np.inf],labels=['0-.5','>.5-1','>1-2','>2'])
    p['position_bin']=pd.cut(p.Jarak,[0,.25,.5,.75,np.nextafter(1.,2.)],right=False,labels=['0-.25','.25-.5','.5-.75','.75-1']).astype('object').fillna('outside_0_1');p['fp']=((p.y==0)&(p.pred==1)).astype(int);p['fn']=((p.y==1)&(p.pred==0)).astype(int)
    rows=[]
    for kind in ['distance_bin','position_bin','group']:
        for (rep,k),g in p.groupby(['repeat',kind],observed=True):
            n1=int(g.y.sum());n0=len(g)-n1;fp=int(g.fp.sum());fn=int(g.fn.sum());rows.append(dict(kind=kind,bin=k,repeat=int(rep),n=len(g),n_low=n0,n_high=n1,fp=fp,fn=fn,error_rate=(fp+fn)/len(g),fpr=fp/n0 if n0 else np.nan,fnr=fn/n1 if n1 else np.nan,ba=1-(fp/n0+fn/n1)/2 if n0 and n1 else np.nan))
    return pd.DataFrame(rows)
def read_stage(out,stage,model=None):
    rows=[]
    for r in range(1,6):
        for f in range(1,6):
            p=out/f'{stage}_{model or "all"}_r{r}_f{f}';m=readj(p/'done.json')
            for k,v in m['files'].items():req(sha(p/k)==v,'Corrupt job '+str(p))
            rows.append(pd.read_csv(p/'predictions.csv'))
    return pd.concat(rows,ignore_index=True)
def main():
    a=argparse.ArgumentParser();a.add_argument('--lock',type=Path,required=True);a.add_argument('--runs',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--stage',choices=['information','families','threshold16','robustness','identity'],required=True);args=a.parse_args();d,_,_=load(args.lock);req(readj(args.runs/'run_identity.json')['release_sha256']==sha(args.lock/'release.json'),'Run/lock mismatch');out=args.out;req(not out.exists(),'Analysis output must not exist');out.mkdir(parents=True)
    p=pd.concat([read_stage(args.runs,'families',m) for m in ['LR','KNN','SVM','RF','MLP','DCN','TabNet']],ignore_index=True) if args.stage=='families' else read_stage(args.runs,args.stage)
    allmet=[];allerr=[];preds={}
    for (m,e,t,s),q in p.groupby(['model','experiment','threshold','seed']):
        reps={1} if e=='seed_sensitivity' else set(range(1,6));req(set(q.repeat)==reps,'Incomplete repeats');req(all(set(g.No)==set(d.No) and g.No.is_unique for _,g in q.groupby('repeat')),'Incomplete OOF coverage');req((q.pred==(q.probability>=q.cutoff).astype(int)).all(),'Cutoff mismatch')
        k=(m,e,int(t),int(s));preds[k]=q;allmet.append(per_repeat(q).assign(model=m,experiment=e,threshold=t,seed=s))
        if t==15 and s==42 and e in ['family','fixed_01','fixed_30','fixed_31','policy_02']:allerr.append(error_table(q).assign(model=m,experiment=e))
    met=pd.concat(allmet);met.to_csv(out/'metrics_by_repeat.csv',index=False);met.groupby(['model','experiment','threshold','seed']).ba.agg(['mean','std','min','max']).to_csv(out/'ba_summary.csv')
    if allerr:
        errs=pd.concat(allerr);errs.to_csv(out/'error_profiles.csv',index=False);cols=['n','n_low','n_high','fp','fn','error_rate','fpr','fnr','ba'];errs.groupby(['model','experiment','kind','bin'],dropna=False)[cols].mean().to_csv(out/'error_profiles_mean_over_repeats.csv')
    con={}
    if args.stage=='information':
        full=preds['ADD','fixed_31',15,42]
        for tag in ['fixed_01','fixed_30','policy_01','policy_02','policy_03','policy_05']:
            r=paired(full,preds['ADD',tag,15,42]);con[tag]=r
            if tag.startswith('policy'):r['sufficiency']=suff(r,int(tag[-2:])/100)
        r=paired(preds['ADD','fixed_30',15,42],preds['ADD','policy_no_position',15,42]);r['sufficiency']=suff(r,.02);con['policy_no_position']=r
        p[p.experiment.str.startswith('policy')][['experiment','repeat','outer_fold','subset']].drop_duplicates().groupby(['experiment','subset']).size().rename('selection_count').to_csv(out/'selection_frequency.csv')
    elif args.stage=='families':con['DCN_minus_LR']=paired(preds['DCN','family',15,42],preds['LR','family',15,42])
    elif args.stage=='robustness':
        base=read_stage(args.runs,'information');rows=[];flags=d.set_index('No')[['Flag_weight','Flag_position_expanded']]
        for (m,e,t,s),q in preds.items():
            suffix=e.split('_')[-1];b=base[(base.model=='ADD')&(base.experiment=='fixed_'+suffix)]
            for cohort in ['all','common']:
                if cohort=='common':
                    ok=~flags.Flag_weight if e.startswith('D3') else ~flags.Flag_position_expanded if e.startswith('D4plus') else ~(flags.Flag_weight|flags.Flag_position_expanded) if e.startswith('D5plus') else pd.Series(True,index=flags.index)
                    ids=set(ok[ok].index);qq=q[q.No.isin(ids)];bb=b[b.No.isin(ids)]
                else:qq=q;bb=b
                rows.append(dict(experiment=e,cohort=cohort,n=qq.No.nunique(),ba_candidate=per_repeat(qq).ba.mean(),ba_base=per_repeat(bb).ba.mean()))
        pd.DataFrame(rows).to_csv(out/'robustness_common_cohort.csv',index=False)
    dump(out/'paired_contrasts.json',con)
    if args.stage=='families':
        cc=[]
        for rep in range(1,6):
            for f in range(1,6):
                for z in readj(args.runs/f'families_LR_r{rep}_f{f}'/'coefficients.json'):cc.append(dict(**z,repeat=rep,outer_fold=f))
        pd.DataFrame(cc).to_csv(out/'linear_LR_coefficients.csv',index=False)
        d[list(['Jarak','Panjang','Drata','Keliling','Berat','Brix'])].corr().to_csv(out/'pearson.csv');d[list(['Jarak','Panjang','Drata','Keliling','Berat','Brix'])].corr(method='spearman').to_csv(out/'spearman.csv')
    dump(out/'status.json',{'status':'COMPLETE_FOR_STAGE','stage':args.stage,'measurement_verified':False,'files':{x.name:sha(x) for x in sorted(out.iterdir())}})
if __name__=='__main__':main()
