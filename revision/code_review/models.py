"""R01 model grids. No implicit feature selection or access to target columns."""
from itertools import product
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, SplineTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
FEATURES=('Jarak','Panjang','Drata','Keliling','Berat')
P=(FEATURES[0],); M=FEATURES[1:]; F=FEATURES
SUBSETS=tuple(tuple(f for j,f in enumerate(F) if m&(1<<j)) for m in range(1,32))
def mask(s): return sum(1<<F.index(f) for f in s)
def validate_features(s):
    if tuple(s) not in SUBSETS: raise ValueError('Noncanonical or forbidden feature set')
def grids(name):
    if name in ('LR','ADD'): return [dict(C=c) for c in [.1,1,10]]
    if name=='KNN': return [dict(n_neighbors=k,weights=w) for k,w in product([5,11,21],['uniform','distance'])]
    if name=='SVM': return [dict(kernel='linear',C=c) for c in [.1,1,10]]+[dict(kernel='rbf',C=c,gamma=g) for c,g in product([1,10],['scale',.1])]
    if name=='RF': return [dict(max_depth=d,min_samples_leaf=l) for d,l in product([6,None],[3,8])]
    if name=='MLP': return [dict(hidden_layer_sizes=h,max_iter=e) for h,e in product([(32,),(32,16)],[100,300])]
    if name=='DCN': return [dict(cross=c,deep=d,dropout=p,epochs=e) for (c,d,p),e in product([(1,(16,8),0),(2,(32,16),.1)],[30,60])]
    if name=='TabNet': return [dict(n_d=n,n_steps=s,gamma=g,epochs=e) for (n,s,g),e in product([(8,3,1.2),(16,5,1.5)],[30,60])]
    raise ValueError(name)
class IQRClip(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None):
        q1,q3=np.quantile(X,[.25,.75],axis=0); d=q3-q1; self.lo_=q1-1.5*d; self.hi_=q3+1.5*d;return self
    def transform(self,X):return np.clip(X,self.lo_,self.hi_)
def prep(name,s,variant='standard'):
    validate_features(s); steps=[]
    if variant=='clip':steps.append(('clip',IQRClip()))
    if name=='ADD' and 'Jarak' in s:
        steps.append(('basis',ColumnTransformer([('position',SplineTransformer(knots=np.array([[0],[.25],[.5],[.75],[1.]]),degree=3,include_bias=False,extrapolation='linear'),[s.index('Jarak')])],remainder='passthrough')))
    if name!='RF':steps.append(('scale',RobustScaler() if variant=='robust' else StandardScaler()))
    return Pipeline(steps) if steps else None
class DeepPredictor:
    def __init__(self,name,cfg,seed,pre):self.name=name;self.cfg=cfg;self.seed=seed;self.pre=pre
    def fit(self,X,y):
        X=self.pre.fit_transform(X).astype('float32'); c=self.cfg
        if self.name=='DCN':
            import tensorflow as tf
            tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(self.seed)
            tf.config.experimental.enable_op_determinism()
            class Cross(tf.keras.layers.Layer):
                def build(self,shapes):
                    d=int(shapes[0][-1]);self.w=self.add_weight(name='w',shape=(d,1),initializer='glorot_uniform');self.b=self.add_weight(name='b',shape=(d,),initializer='zeros')
                def call(self,inputs):
                    x0,x=inputs;return x0*tf.matmul(x,self.w)+self.b+x
            inp=tf.keras.Input(shape=(X.shape[1],)); cross=inp;deep=inp
            for _ in range(c['cross']):cross=Cross()([inp,cross])
            for j,u in enumerate(c['deep']):
                deep=tf.keras.layers.Dense(u,activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-4))(deep)
                if c['dropout']:deep=tf.keras.layers.Dropout(c['dropout'],seed=self.seed+j)(deep)
            out=tf.keras.layers.Dense(1,activation='sigmoid')(tf.keras.layers.Concatenate()([cross,deep]));self.model=tf.keras.Model(inp,out)
            self.model.compile(optimizer=tf.keras.optimizers.Adam(.001),loss='binary_crossentropy')
            self.model.fit(X,y,epochs=c['epochs'],batch_size=32,verbose=0)
        else:
            import torch
            from pytorch_tabnet.tab_model import TabNetClassifier
            torch.manual_seed(self.seed);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
            self.model=TabNetClassifier(n_d=c['n_d'],n_a=c['n_d'],n_steps=c['n_steps'],gamma=c['gamma'],lambda_sparse=.001,mask_type='sparsemax',optimizer_fn=torch.optim.Adam,optimizer_params={'lr':.01},seed=self.seed,device_name='cpu',verbose=0)
            self.model.fit(X,y,eval_set=[],max_epochs=c['epochs'],patience=0,batch_size=256,virtual_batch_size=128,num_workers=0,drop_last=False)
        return self
    def predict_proba(self,X):
        X=self.pre.transform(X).astype('float32')
        if self.name=='DCN':
            p=self.model.predict(X,verbose=0).ravel();return np.column_stack([1-p,p])
        return self.model.predict_proba(X)
def fit_model(name,cfg,s,X,y,groups,seed=42,variant='standard'):
    validate_features(s); X=np.asarray(X,float);y=np.asarray(y,int);groups=np.asarray(groups)
    if X.ndim!=2 or X.shape[1]!=len(s) or not np.isfinite(X).all() or set(y)!={0,1}:raise ValueError('Invalid fit inputs')
    if name in ('DCN','TabNet'):return DeepPredictor(name,cfg,seed,prep(name,s,variant)).fit(X,y)
    if name in ('LR','ADD'):est=LogisticRegression(**cfg,solver='lbfgs',max_iter=2000)
    elif name=='KNN':est=KNeighborsClassifier(**cfg,p=2,n_jobs=1)
    elif name=='SVM':est=SVC(**cfg,probability=False,random_state=seed)
    elif name=='RF':est=RandomForestClassifier(**cfg,n_estimators=200,max_features='sqrt',bootstrap=True,n_jobs=1,random_state=seed)
    elif name=='MLP':est=MLPClassifier(**cfg,solver='adam',activation='relu',alpha=1e-4,learning_rate_init=.001,batch_size=32,early_stopping=False,tol=0,n_iter_no_change=1000,random_state=seed)
    else:raise ValueError(name)
    pre=prep(name,s,variant);pipe=Pipeline([('pre',pre),('model',est)]) if pre else Pipeline([('model',est)])
    if name=='SVM':
        cv=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42017).split(X,y,groups))
        for tr,va in cv:
            if set(groups[tr])&set(groups[va]) or set(y[tr])!={0,1} or set(y[va])!={0,1}:raise ValueError('SVM grouped calibration invalid')
        pipe=CalibratedClassifierCV(pipe,method='sigmoid',cv=cv,ensemble=False,n_jobs=1)
    return pipe.fit(X,y)
