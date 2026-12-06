"""Regenerate evidence figures from archived consolidated tables (no model fitting)."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; T=ROOT/'tables'; F=ROOT/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
c=pd.read_csv(T/'S02_all_paired_contrasts.csv'); c=c[c.endpoint=='ba'].set_index('contrast')
def save(fig,name):
 fig.tight_layout();fig.savefig(F/(name+'.png'),bbox_inches='tight');fig.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
# Two independently scaled panels preserve small-effect visibility.
fig,axes=plt.subplots(1,2,figsize=(8.6,3.25),sharey=True)
for ax,suffix,title in zip(axes,['F_minus_P','F_minus_M'],['Morphometry added to position','Position added to morphometry']):
 d=c.loc[[m+'_'+suffix for m in ['ADD','LR','RF']]];y=np.arange(3);v=d.point.to_numpy()*100
 ax.errorbar(v,y,xerr=[v-d.lo.to_numpy()*100,d.hi.to_numpy()*100-v],fmt='o',capsize=4);ax.axvline(0,linestyle=':',linewidth=1);ax.set_yticks(y,['ADD','LR','RF']);ax.set_title(title);ax.set_xlabel('BA difference (percentage points)');ax.grid(axis='x',alpha=.2)
 if suffix=='F_minus_P':ax.axvline(2,linestyle='--',linewidth=1)
axes[0].invert_yaxis()
save(fig,'F1_incremental')
s=pd.read_csv(T/'T02_fixed_subsets.csv');fig,ax=plt.subplots(figsize=(6.8,3.8));
for b,g in s.groupby('has_position'):
 x=g.feature_count.astype(float).copy()
 for _,h in g.groupby('feature_count'):
  if len(h)>1:x.loc[h.index]+=np.linspace(-.12,.12,len(h))
 ax.scatter(x,g.ba,s=30,label='Position available' if b else 'Position unavailable',alpha=.8,marker='o' if b else 'x')
ax.set_xticks(range(1,6));ax.set_xlabel('Predictor count');ax.set_ylabel('Mean balanced accuracy');ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'F2_subsets')
s=pd.read_csv(T/'T05_sufficiency.csv');ids=['ADD_F_minus_P','LR_F_minus_P','RF_F_minus_P','D2_F_minus_P_safe_resampling','D3_all_F_minus_P','D3_common_F_minus_P','D4plus_all_F_minus_P','D4plus_common_F_minus_P','D5plus_all_F_minus_P','D5plus_common_F_minus_P','robust_scaler_all_F_minus_P','iqr_clip_all_F_minus_P','threshold16_F_minus_P']; labels=['ADD D1','LR D1','RF D1','ADD D2 (exploratory)','D3 all','D3 common','D4+ all','D4+ common','D5+ all','D5+ common','RobustScaler','IQR clipping','16 °Bx'];d=s.set_index('contrast').loc[ids];fig,ax=plt.subplots(figsize=(7,5.2));ax.barh(labels,d.ba*100);ax.invert_yaxis();ax.axvline(2,ls='--',label='Candidate BA margin');ax.set_xlabel('One-sided adjusted BA loss upper bound (pp)');ax.legend(loc='lower right');save(fig,'F3_sufficiency')
e=pd.read_csv(T/'T08_error_strata.csv');fig,ax=plt.subplots(figsize=(7,3.8));bins=['0-.5','>.5-1','>1-2','>2'];
for threshold,pre in [(15,'fixed'),(16,'pmf')]:
 for i,lab in [(1,'P'),(31,'F')]:
  d=e[(e.model=='ADD')&(e.experiment==f'{pre}_{i:02d}')&(e.threshold==threshold)&(e.kind=='distance')].set_index('bin').loc[bins];ax.plot(range(4),100*d.error_rate,marker='o',linestyle='-' if threshold==15 else '--',label=f'{lab}, {threshold} °Bx')
ax.set_xticks(range(4),['0–0.5','>0.5–1','>1–2','>2']);ax.set_xlabel('Distance from actual Brix threshold (°Bx)');ax.set_ylabel('Mean error rate (%)');ax.legend(ncol=2);ax.grid(axis='y',alpha=.2);save(fig,'F4_threshold_errors')
