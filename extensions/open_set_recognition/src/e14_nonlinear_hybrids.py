"""Exploratory E14: frozen E13 models, known-only calibration, hybrid gates.
No fitting on official test. Run from repository root.
"""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import f1_score, roc_auc_score
import e13_nonlinear as e
OUT=e.base.EXT/'results/14_nonlinear_hybrids'
TARGETS=(.90,.95,.98)
def rank(ref,x):
    return np.searchsorted(np.sort(ref),x,side='right')/len(ref)
def conditional(o,t,op,tp):
    a=rank(o,o); b=rank(o,t)
    for c in np.unique(op):
        v=o[op==c]; w=len(v)/(len(v)+100)
        a[op==c]=(1-w)*a[op==c]+w*rank(v,v)
        b[tp==c]=(1-w)*b[tp==c]+w*rank(v,t[tp==c])
    return a,b

def rules(o,t,op,tp):
    yield 'global',o,t
    yield 'conditional_percentile',*conditional(o,t,op,tp)
    # Center scores by predicted-class quantiles, then jointly calibrate.
    for q in TARGETS:
        g=np.quantile(o,q); a=o-g; b=t-g
        for c in np.unique(op):
            v=o[op==c]; w=len(v)/(len(v)+100)
            delta=w*(np.quantile(v,q)-g)
            a[op==c]-=delta; b[tp==c]-=delta
        yield f'regularized_{q:.2f}',a,b

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--only',nargs='+',type=int,default=list(range(1,13))); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    freeze=json.loads((e.OUT/'freeze.json').read_text()); assert e.sha(Path(e.__file__))==freeze['source_sha']
    for name,digest in freeze['models'].items(): assert e.sha(e.OUT/name)==digest
    raw=e.base.raw_root(); x,y,s=e.base.load_split(raw,'train'); xt,yt,st=e.base.load_split(raw,'test'); assert not np.intersect1d(s,st).size
    for u in args.only:
        dest=OUT/f'unknown_{u:02d}.csv'; assert not dest.exists(),dest
        b=load(e.OUT/f'unknown_{u:02d}.joblib'); idx=np.flatnonzero(y!=u); assert np.array_equal(y[idx],b['known_y']); known=yt!=u; labels=np.unique(y[idx]); truth=np.where(known,yt,0)
        O={}; T={}; OP={}; TP={}
        for family,(pair,geo,(op,os)) in b['models'].items():
            tp,ts=e.score(pair,geo,xt); OP[family]=op; TP[family]=tp
            for k in os: O[family+'_'+k]=os[k]; T[family+'_'+k]=ts[k]
        # Reuse original LR OOF and test scores, with explicit row alignment.
        p=e.base.EXT/'results/02_alternative_novelty_scores/model_cache'
        a=pd.read_csv(p/f'unknown_{u:02d}_oof.csv').set_index('row_index').loc[idx]
        z=pd.read_csv(p/f'unknown_{u:02d}_test.csv').set_index('test_row_index').loc[np.arange(len(yt))]
        assert np.array_equal(a.true_activity_id,y[idx]) and np.array_equal(z.true_activity_id,yt)
        assert np.array_equal(a.subject_id,s[idx]) and np.array_equal(z.subject_id,st)
        OP['lr']=a.predicted_activity_id.to_numpy(); TP['lr']=z.closed_prediction.to_numpy()
        for k in ('msp','entropy','mahalanobis'): O['lr_'+k]=a[k].to_numpy(); T['lr_'+k]=z[k].to_numpy()
        p=e.base.EXT.parents[1]/'results/pooled_knn_lr'
        # Repository root is two levels above extension directory.
        a=pd.read_csv(p/f'oof/unknown_{u:02d}.csv').set_index('row_index').loc[idx]
        z=pd.read_csv(p/f'predictions/unknown_{u:02d}.csv'); z=z[np.isclose(z.target_known_acceptance,.95)].set_index('test_row_index').loc[np.arange(len(yt))]
        assert np.array_equal(a.true_activity_id,y[idx]) and np.array_equal(z.true_activity_id,yt)
        assert np.array_equal(a.subject_id,s[idx]) and np.array_equal(z.subject_id,st)
        O['knn']=a.novelty_score.to_numpy(); T['knn']=z.novelty_score.to_numpy()
        rows=[]
        def evaluate(clf,name,cal,o,t,q):
            assert np.isfinite(o).all() and np.isfinite(t).all()
            th=np.quantile(o,q); r=t>th; pred=np.where(r,0,TP[clf]); rows.append(dict(unknown_class=u,classifier=clf,detector=name,calibration=cal,target=q,known_acceptance=(~r[known]).mean(),unknown_recall=r[~known].mean(),known_macro_acceptance=np.mean([(~r[yt==c]).mean() for c in labels]),known_macro_f1=f1_score(truth,pred,labels=labels,average='macro',zero_division=0),open_macro_f1=f1_score(truth,pred,labels=np.r_[0,labels],average='macro',zero_division=0),auroc=roc_auc_score(~known,t),oof_acceptance=(o<=th).mean(),closed_known_accuracy=(TP[clf][known]==yt[known]).mean()))
        for clf in ('lr','mlp','svm','rf'):
            for name in O:
                for cal,o,t in rules(O[name],T[name],OP[clf],TP[clf]):
                    for q in TARGETS:
                        if cal.startswith('regularized') and cal!=f'regularized_{q:.2f}': continue
                        evaluate(clf,name,cal,o,t,q)
            # Fixed fusion and bidirectional rescue. All scores transformed on known OOF only.
            for primary,secondary in [('knn','mlp_entropy'),('knn','mlp_embedding_mahalanobis'),('mlp_embedding_mahalanobis','mlp_entropy'),('mlp_embedding_mahalanobis','lr_entropy'),('knn','lr_entropy'),('mlp_embedding_mahalanobis','rf_entropy')]:
                a,b=conditional(O[primary],T[primary],OP[clf],TP[clf]); c,d=conditional(O[secondary],T[secondary],OP[clf],TP[clf]); name=primary+'+'+secondary
                for q in TARGETS:
                    for mode,oo,tt in [('max',np.maximum(a,c),np.maximum(b,d)),('mean',(a+c)/2,(b+d)/2),('min',np.minimum(a,c),np.minimum(b,d))]: evaluate(clf,name,mode,oo,tt,q)
                    # Provisional high-sensitivity rejection; rescue low secondary scores,
                    # and challenge provisional acceptance with high secondary scores.
                    # Continuous priority score permits joint OOF budget calibration.
                    for lo,hi in [(.25,.95),(.50,.95),(.50,.98)]:
                        def rescue(v,w): return np.where(v>.90,np.where(w<lo,v-.5,v),np.where(w>hi,np.maximum(v,w),v))
                        evaluate(clf,name,f'rescue_{lo}_{hi}',rescue(a,c),rescue(b,d),q)
        pd.DataFrame(rows).to_csv(dest,index=False); print('E14 LOCO',u,'rows',len(rows),flush=True)
    paths=[OUT/f'unknown_{u:02d}.csv' for u in range(1,13)]
    if all(p.exists() for p in paths):
        df=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True); df.to_csv(OUT/'loco_metrics.csv',index=False)
        summary=df.groupby(['classifier','detector','calibration','target']).mean(numeric_only=True).drop(columns='unknown_class').reset_index(); summary.to_csv(OUT/'summary.csv',index=False)
        primary=summary[summary.target==.95].sort_values('open_macro_f1',ascending=False); primary.to_csv(OUT/'primary_summary.csv',index=False); print(primary.head(25).round(4).to_string(index=False)); print('E14 COMPLETE')
if __name__=='__main__': main()
