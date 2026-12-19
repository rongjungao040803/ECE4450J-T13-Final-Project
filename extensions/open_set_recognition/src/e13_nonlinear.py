"""E13: fixed-grid nonlinear classifiers, subject-disjoint OOF calibration.
Run from repository root; develop and test are separate phases.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score, roc_auc_score
from joblib import dump, load
import e10_optimized_fusion as base
OUT=base.EXT/'results/13_nonlinear_representation'
GRID={'mlp64':('mlp',(64,),.001),'mlp128_32':('mlp',(128,32),.001),'mlp128_64':('mlp',(128,64),.01),'rf_leaf1':('rf',1),'rf_leaf3':('rf',3),'svm1':('svm',1),'svm10':('svm',10)}
TARGETS=(.90,.95,.98)
def fit(key,x,y):
    spec=GRID[key]; scaler=StandardScaler().fit(x); z=scaler.transform(x)
    if spec[0]=='mlp': m=MLPClassifier(hidden_layer_sizes=spec[1],alpha=spec[2],max_iter=350,random_state=42,early_stopping=False)
    elif spec[0]=='rf': m=RandomForestClassifier(n_estimators=200,min_samples_leaf=spec[1],class_weight='balanced',random_state=42,n_jobs=4)
    else: m=SVC(C=spec[1],gamma='scale',probability=False,decision_function_shape='ovr',random_state=42)
    m.fit(z,y); return scaler,m

def embedding(m,z):
    for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]): z=np.maximum(z@w+b,0)
    return z

def detector_fit(pair,x,y):
    sc,m=pair
    if not isinstance(m,MLPClassifier): return None
    z=embedding(m,sc.transform(x)); es=StandardScaler().fit(z); z=es.transform(z)
    centers=np.array([z[y==c].mean(0) for c in m.classes_]); residual=z-centers[np.searchsorted(m.classes_,y)]
    cov=LedoitWolf().fit(residual); nn=NearestNeighbors(n_neighbors=9,n_jobs=4).fit(z)
    return es,centers,cov.precision_,nn

def score(pair,geo,x):
    sc,m=pair; z=sc.transform(x); p=m.predict(z)
    if isinstance(m,SVC):
        d=np.sort(m.decision_function(z),axis=1); return p,{'margin':-(d[:,-1]-d[:,-2])}
    prob=m.predict_proba(z); d={'msp':1-prob.max(1),'entropy':-np.sum(prob*np.log(np.clip(prob,1e-15,1)),axis=1)}
    if geo is not None:
        es,centers,prec,nn=geo; h=es.transform(embedding(m,z)); r=h[:,None,:]-centers[None,:,:]
        d['embedding_mahalanobis']=np.einsum('ncd,de,nce->nc',r,prec,r).min(1)
        d['embedding_knn']=nn.kneighbors(h,return_distance=True)[0][:,-1]
    return p,d

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def develop(x,y,s,only):
    OUT.mkdir(parents=True,exist_ok=True)
    for u in only:
        dest=OUT/f'unknown_{u:02d}.joblib'
        if dest.exists(): raise FileExistsError(dest)
        idx=np.flatnonzero(y!=u); xx,yy,ss=x[idx],y[idx],s[idx]
        folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(xx,yy,ss)); records=[]; banks={}
        for key in GRID:
            pp=np.empty(len(yy),int); scores={}; fs=[]
            for tr,va in folds:
                assert not np.intersect1d(ss[tr],ss[va]).size
                pair=fit(key,xx[tr],yy[tr]); geo=detector_fit(pair,xx[tr],yy[tr]); p,d=score(pair,geo,xx[va]); pp[va]=p
                for k,v in d.items(): scores.setdefault(k,np.empty(len(yy)))[va]=v
                fs.append(f1_score(yy[va],p,average='macro',labels=np.unique(yy),zero_division=0))
            records.append({'candidate':key,'mean_fold_f1':float(np.mean(fs))}); banks[key]=(pp,scores)
            print(u,key,round(np.mean(fs),4),flush=True)
        selected={family:max((r for r in records if GRID[r['candidate']][0]==family),key=lambda r:r['mean_fold_f1'])['candidate'] for family in ('mlp','rf','svm')}
        models={}
        for family,key in selected.items():
            pair=fit(key,xx,yy); models[family]=(pair,detector_fit(pair,xx,yy),banks[key])
        dump({'u':u,'selected':selected,'records':records,'models':models,'known_y':yy},dest,compress=3)
    paths=[OUT/f'unknown_{u:02d}.joblib' for u in range(1,13)]
    if all(p.exists() for p in paths):
        freeze={'source_sha':sha(Path(__file__)),'models':{p.name:sha(p) for p in paths},'grid':GRID}
        (OUT/'freeze.json').write_text(json.dumps(freeze,indent=2)); print('E13 DEVELOPMENT FREEZE COMPLETE')

def test(x,y,s):
    freeze=json.loads((OUT/'freeze.json').read_text()); assert freeze['source_sha']==sha(Path(__file__))
    for name,digest in freeze['models'].items(): assert sha(OUT/name)==digest
    dest=OUT/'test_loco_metrics.csv'; assert not dest.exists()
    rows=[]
    for u in range(1,13):
        b=load(OUT/f'unknown_{u:02d}.joblib'); known=y!=u; truth=np.where(known,y,0); labels=[c for c in range(1,13) if c!=u];
        for family,(pair,geo,(op,os)) in b['models'].items():
            p,ts=score(pair,geo,x)
            for name in os:
                for target in TARGETS:
                    threshold=np.quantile(os[name],target); reject=ts[name]>threshold; pred=np.where(reject,0,p)
                    rows.append(dict(unknown_class=u,detector=family+'_'+name,target=target,known_acceptance=(~reject[known]).mean(),unknown_recall=reject[~known].mean(),known_macro_acceptance=np.mean([(~reject[y==c]).mean() for c in labels]),known_macro_f1=f1_score(truth,pred,labels=labels,average='macro',zero_division=0),open_macro_f1=f1_score(truth,pred,labels=[0]+labels,average='macro',zero_division=0),auroc=roc_auc_score(~known,ts[name]),closed_known_accuracy=(p[known]==y[known]).mean(),oof_acceptance=(os[name]<=threshold).mean()))
        print('Official LOCO',u,flush=True)
    df=pd.DataFrame(rows); df.to_csv(dest,index=False); summary=df.groupby(['detector','target']).mean(numeric_only=True).drop(columns='unknown_class').reset_index(); summary.to_csv(OUT/'test_summary.csv',index=False); print(summary[summary.target==.95].round(4).to_string(index=False))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['develop','test'],required=True); ap.add_argument('--only',type=int,nargs='+',default=list(range(1,13))); a=ap.parse_args(); raw=base.raw_root(); x,y,s=base.load_split(raw,'train')
    if a.phase=='develop': develop(x,y,s,a.only)
    else:
        xt,yt,st=base.load_split(raw,'test'); assert not np.intersect1d(s,st).size; test(xt,yt,st)
if __name__=='__main__': main()
