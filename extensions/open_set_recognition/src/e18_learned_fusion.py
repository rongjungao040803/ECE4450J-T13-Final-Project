#!/usr/bin/env python3
"""E18: learned novelty fusion, nested train-only subject and proxy-task holdouts.
Run from repository root. Requires e15_sensor_experts.py and the E6 feature map.
Separate development and test; never overwrite completed checkpoints.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import e15_sensor_experts as e

OUT = e.EXT / "results/18_learned_fusion"
MODES = ("full", "accel", "gyro")
TARGETS = (.90, .95, .98)
PRIMARY = .95
RAW = ("entropy", "msp", "margin", "centroid", "proto4", "radius4", "knn9")
# Global then class-conditional percentile for each raw score; two extra features.
NAMES = tuple(f"{k}_{r}" for k in RAW for r in ("global", "conditional")) + ("disagreement", "geo_ambiguity")
COMPACT = [i for i,k in enumerate(NAMES) if not k.startswith("knn9_")]
EXTENDED = list(range(len(NAMES)))
FIXED = ("knn_raw", "entropy_conditional", "max_entropy_proto4", "max_entropy_knn9")
LEARNED = ("lr_compact", "lr_extended", "hgb_compact", "hgb_extended")
METHODS = FIXED + LEARNED
METRICS = ("known_acceptance","known_macro_acceptance","unknown_recall",
           "known_macro_f1","open_macro_f1","auroc","closed_known_accuracy")


def registration(raw):
    return dict(experiment="nested proxy-task learned novelty fusion",
                source_sha256=e.sha(Path(__file__)), helper_sha256=e.sha(Path(e.__file__)),
                mapping_sha256=e.sha(e.MAPPING),
                train_sha256={f:e.sha(raw/"Train"/f) for f in
                              ("X_train.txt","y_train.txt","subject_id_train.txt")},
                modes=list(MODES), targets=list(TARGETS), primary=PRIMARY,
                methods=list(METHODS), features=list(NAMES), seed=42,
                base=dict(lr_C=.1, pca_max=128, prototype_count=4,
                          radius_shrinkage=30, knn=9),
                meta=dict(lr_C=1., hgb_max_iter=45, hgb_max_leaf_nodes=7,
                          hgb_min_samples_leaf=50, hgb_learning_rate=.1),
                protocol="Actual withheld activity excluded everywhere in development. "
                         "Three subject folds and three disjoint proxy-task groups. "
                         "Validation proxy classes excluded as pseudo-unknown tasks, "
                         "not necessarily as known classes in other proxy tasks. "
                         "Within outer training subjects, complementary inner fits "
                         "produce score banks. Meta calibration for official test is "
                         "cross-fitted by outer subject group; final meta fit uses "
                         "outer-heldout proxy banks across all Train subjects. "
                         "Official Test previously examined; all comparisons exploratory.",
                selection="Within each actual LOCO/mode, on proxy validation only: "
                          "require mean KA>=.94 and macro KA>=.90; among feasible "
                          "candidates within .01 F1 of best feasible, maximize unknown "
                          "recall; fallback highest F1. Deterministic name tie-break.")


def subject_groups(y,s,u):
    keep=y!=u
    labels=np.unique(y[keep])
    # A deterministic, known-only stratified subject split. Find first partition
    # with all known activities represented in each group, including rare transitions.
    for seed in range(42,142):
        folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed)
                   .split(np.zeros(keep.sum()),y[keep],s[keep]))
        groups=[np.unique(s[keep][va]) for _,va in folds]
        if all(np.array_equal(np.unique(y[keep & np.isin(s,g)]),labels) for g in groups):
            assert len(np.unique(np.concatenate(groups)))==len(np.unique(s[keep]))
            assert sum(map(len,groups))==len(np.unique(s[keep]))
            return groups,seed
    raise RuntimeError("Could not form three subject groups with complete known-class support")


def fit_base(x,y):
    labels=np.unique(y)
    sc=StandardScaler().fit(x)
    z=sc.transform(x)
    lr=LogisticRegression(C=.1,max_iter=2000,random_state=42).fit(z,y)
    pca=PCA(n_components=min(128,z.shape[1],len(z)-1),
            svd_solver="randomized",random_state=42)
    h=pca.fit_transform(z)
    L,centers=e.fit_geometry(h,y)
    w=solve_triangular(L,h.T,lower=True,check_finite=False).T
    cc,rr,classes=[],[],[]
    for c in labels:
        v=w[y==c]
        km=KMeans(n_clusters=min(4,len(v)),n_init=1,max_iter=60,
                  random_state=442+int(c),algorithm="lloyd").fit(v)
        var=float(np.mean(np.sum((v-v.mean(0))**2,axis=1)))
        for i,point in enumerate(km.cluster_centers_):
            pts=v[km.labels_==i]
            if not len(pts): continue
            radius=np.sqrt(max((np.sum((pts-point)**2)+30*var)/(len(pts)+30),
                               var*1e-8,1e-12))
            cc.append(point); rr.append(radius); classes.append(c)
    nn=NearestNeighbors(n_neighbors=9,algorithm="brute",n_jobs=4).fit(w)
    return dict(sc=sc,lr=lr,pca=pca,L=L,centers=centers,labels=labels,
                proto=np.stack(cc),radius=np.array(rr),proto_classes=np.array(classes),nn=nn)


def raw_score(b,x,rows):
    z=b["sc"].transform(x)
    prob=b["lr"].predict_proba(z)
    pred=b["lr"].classes_[prob.argmax(1)]
    p=np.sort(prob,axis=1)
    w=solve_triangular(b["L"],b["pca"].transform(z).T,lower=True,check_finite=False).T
    dc=cdist(w,b["centers"])
    dp=cdist(w,b["proto"])
    dclass=np.stack([dp[:,b["proto_classes"]==c].min(1) for c in b["labels"]],axis=1)
    dd=np.sort(dclass,axis=1)
    disagreement=(b["labels"][dclass.argmin(1)]!=pred).astype(float)
    ambiguity=dd[:,0]/np.maximum(dd[:,1],1e-12)
    raw=np.column_stack([-np.sum(prob*np.log(np.clip(prob,1e-15,1)),axis=1),
                         1-p[:,-1],1-(p[:,-1]-p[:,-2]),dc.min(1),dp.min(1),
                         (dp/b["radius"]).min(1),
                         b["nn"].kneighbors(w,return_distance=True)[0][:,-1]])
    assert np.isfinite(raw).all()
    return dict(rows=np.asarray(rows),pred=pred,raw=raw,extra=np.column_stack([disagreement,ambiguity]))


def subset(b,mask):
    return {k:v[mask] for k,v in b.items()}


def join(banks):
    return {k:np.concatenate([b[k] for b in banks],axis=0) for k in banks[0]}


def features(query,reference):
    # Reference rows are known ONLY for that base-model task.
    assert len(reference["rows"])>0
    cols=[]
    for j in range(len(RAW)):
        a=reference["raw"][:,j]; b=query["raw"][:,j]
        glob=np.searchsorted(np.sort(a),b,side="right")/len(a)
        cond=glob.copy()
        for c in np.unique(query["pred"]):
            local=a[reference["pred"]==c]
            if not len(local): continue
            m=query["pred"]==c
            weight=len(local)/(len(local)+100)
            cond[m]=(1-weight)*glob[m]+weight*np.searchsorted(np.sort(local),b[m],side="right")/len(local)
        cols.extend([glob,cond])
    f=np.column_stack(cols+[query["extra"]]).astype(np.float32)
    assert np.isfinite(f).all() and f.shape[1]==len(NAMES)
    return dict(rows=query["rows"],pred=query["pred"],f=f,knn=query["raw"][:,-1])


def known(bank,y,p):
    return bank if p is None else subset(bank,y[bank["rows"]]!=p)


def bank_task(x,y,s,groups,u,p):
    # p=None is the actual LOCO task, never sees u even in calibration.
    # For proxy task p, u excluded from every fit/scored row; p is scored only.
    ix=[np.flatnonzero((y!=u)&np.isin(s,g)) for g in groups]
    def fit(indices):
        k=indices if p is None else indices[y[indices]!=p]
        assert not np.any(y[k]==u) and (p is None or not np.any(y[k]==p))
        assert len(np.unique(y[k]))==(11 if p is None else 10)
        return fit_base(x[k],y[k])
    singles={}
    for i in range(3):
        b=fit(ix[i])
        for j in range(3):
            if i!=j: singles[i,j]=raw_score(b,x[ix[j]],ix[j])
    inner={}; outer={}; raw_outer={}
    for g in range(3):
        a,b=[j for j in range(3) if j!=g]
        qa, qb=singles[b,a],singles[a,b]
        ra,rb=known(qa,y,p),known(qb,y,p)
        # Each inner group uses the opposite group's known score distribution.
        inner[g]=join([features(qa,rb),features(qb,ra)])
        assert not np.isin(s[inner[g]["rows"]],groups[g]).any()
        model=fit(np.r_[ix[a],ix[b]])
        q=raw_score(model,x[ix[g]],ix[g])
        outer[g]=features(q,join([ra,rb]))
        raw_outer[g]=q
        assert np.isin(s[q["rows"]],groups[g]).all()
    return inner,outer,raw_outer


def train_meta(banks,y,name):
    # Each pseudo-unknown task has equal total weight; known and unknown each
    # receive half. Known activities receive equal weight within the known half.
    X=[]; Y=[]; W=[]
    for p,b in banks.items():
        labels=y[b["rows"]]
        z=(labels==p).astype(int)
        assert z.any() and (~z.astype(bool)).any()
        w=np.empty(len(z)); w[z==1]=.5/z.sum()
        kc=np.unique(labels[z==0])
        for c in kc:
            m=labels==c; w[m]=.5/len(kc)/m.sum()
        X.append(b["f"]); Y.append(z); W.append(w)
    X=np.concatenate(X); Y=np.concatenate(Y); W=np.concatenate(W)
    W*=len(W)/W.sum()
    cols=COMPACT if name.endswith("compact") else EXTENDED
    if name.startswith("lr_"):
        model=LogisticRegression(C=1.,max_iter=1000,random_state=42)
    else:
        model=HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=7,
                 min_samples_leaf=50,learning_rate=.1,early_stopping=False,random_state=42)
    model.fit(X[:,cols],Y,sample_weight=W)
    return model


def detector(b,name,model=None):
    f=b["f"]
    if name=="knn_raw": return b["knn"]
    if name=="entropy_conditional": return f[:,NAMES.index("entropy_conditional")]
    if name in ("max_entropy_proto4","max_entropy_knn9"):
        k="radius4_conditional" if name.endswith("proto4") else "knn9_conditional"
        return np.maximum(f[:,NAMES.index("entropy_conditional")],f[:,NAMES.index(k)])
    cols=COMPACT if name.endswith("compact") else EXTENDED
    return model.predict_proba(f[:,cols])[:,1]


def evaluate(q,y,u,cal,name,model=None,target=PRIMARY):
    yy=y[q["rows"]]; score=detector(q,name,model)
    threshold=float(np.quantile(cal,target))
    assert np.isfinite(score).all()
    return dict(threshold=threshold,oof_acceptance=float(np.mean(cal<=threshold)),
                **e.metrics(yy,q["pred"],score>threshold,score,u))


def choose(df):
    eligible=df[(df.known_acceptance>=.94)&(df.known_macro_acceptance>=.90)]
    if len(eligible):
        eligible=eligible[eligible.open_macro_f1>=eligible.open_macro_f1.max()-.01]
        return eligible.sort_values(["unknown_recall","open_macro_f1","detector"],
                                   ascending=[False,False,True]).iloc[0].detector,"feasible"
    return df.sort_values(["open_macro_f1","unknown_recall","detector"],
                          ascending=[False,False,True]).iloc[0].detector,"fallback"


def develop_mode(x,y,s,u,groups,mode):
    proxies=[p for p in e.CLASSES if p!=u]
    pg=[proxies[i::3] for i in range(3)]
    banks={}
    for p in proxies:
        banks[p]=bank_task(x,y,s,groups,u,p)[:2]
        print(f"    {mode} proxy {p:02d}: base banks complete",flush=True)
    validation=[]
    for g in range(3):
        for fold,held in enumerate(pg):
            train={p:banks[p][0][g] for p in proxies if p not in held}
            assert set(train).isdisjoint(held)
            assert all(not np.any(y[b["rows"]]==u) for b in train.values())
            models={name:train_meta(train,y,name) for name in LEARNED}
            for p in held:
                inner,outer=banks[p]
                cal=known(inner[g],y,p)
                for name in METHODS:
                    model=models.get(name)
                    val=evaluate(outer[g],y,p,detector(cal,name,model),name,model)
                    validation.append(dict(unknown_class=u,mode=mode,subject_fold=g,
                              proxy_group=fold,proxy_unknown=p,detector=name,**val))
    df=pd.DataFrame(validation)
    assert len(df)==3*11*len(METHODS)
    summary=df.groupby("detector",as_index=False)[list(METRICS)].mean()
    selected,reason=choose(summary)
    # Actual unknown u: only known rows appear in these banks.
    ai,ao,ar=bank_task(x,y,s,groups,u,None)
    calibration={name:[] for name in METHODS}
    for g in range(3):
        train={p:banks[p][0][g] for p in proxies}
        assert all(not np.isin(s[b["rows"]],groups[g]).any() for b in train.values())
        for name in METHODS:
            model=train_meta(train,y,name) if name in LEARNED else None
            calibration[name].append(detector(ao[g],name,model))
    calibration={k:np.concatenate(v) for k,v in calibration.items()}
    raw_ref=join([ar[g] for g in range(3)])
    assert np.array_equal(np.sort(raw_ref["rows"]),np.flatnonzero(y!=u))
    assert all(len(v)==len(raw_ref["rows"]) for v in calibration.values())
    final_train={p:join([banks[p][1][g] for g in range(3)]) for p in proxies}
    final_models={name:train_meta(final_train,y,name) for name in LEARNED}
    keep=np.flatnonzero(y!=u)
    base=fit_base(x[keep],y[keep])
    print(f"    {mode}: selected {selected} ({reason})",flush=True)
    print(summary[["detector","known_acceptance","known_macro_acceptance","unknown_recall","open_macro_f1","auroc"]].sort_values("open_macro_f1",ascending=False).round(4).to_string(index=False),flush=True)
    return dict(validation=validation,selected=selected,reason=reason,base=base,
                reference=raw_ref,models=final_models,calibration=calibration)


def verify(b,u,rg,y,s):
    assert b["u"]==u and b["registration_sha256"]==rg
    assert set(b["modes"])==set(MODES)
    assert np.array_equal(b["known_rows"],np.flatnonzero(y!=u))
    gs=np.concatenate(b["subject_groups"])
    assert len(gs)==len(np.unique(gs)) and np.array_equal(np.sort(gs),np.unique(s[y!=u]))
    for mode,a in b["modes"].items():
        assert len(a["validation"])==3*11*len(METHODS)
        assert set(a["models"])==set(LEARNED) and set(a["calibration"])==set(METHODS)
        assert a["selected"] in METHODS
        assert np.array_equal(np.sort(a["reference"]["rows"]),b["known_rows"])


def develop(raw,masks,reg,only):
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/"model_cache"; regfile=OUT/"registration.json"
    if regfile.exists(): assert json.loads(regfile.read_text())==reg,"Registration changed"
    else:
        assert not any(OUT.iterdir()),"Unregistered existing output"
        e.write_json(regfile,reg)
    cache.mkdir(exist_ok=True); rg=e.sha(regfile)
    x,y,s=e.load_split(raw,"train")
    for u in only:
        dest=cache/f"unknown_{u:02d}.joblib"
        if dest.exists():
            verify(joblib.load(dest),u,rg,y,s)
            print(f"LOCO {u:02d}: checkpoint reused"); continue
        t=time.perf_counter(); groups,seed=subject_groups(y,s,u)
        print(f"DEVELOP LOCO {u:02d}; subject groups {[g.tolist() for g in groups]}",flush=True)
        modes={}
        for mode in MODES:
            modes[mode]=develop_mode(x[:,masks[mode]],y,s,u,groups,mode)
        b=dict(u=u,registration_sha256=rg,known_rows=np.flatnonzero(y!=u),
               subject_groups=[g.tolist() for g in groups],split_seed=seed,modes=modes)
        verify(b,u,rg,y,s)
        tmp=dest.with_suffix(".joblib.tmp"); joblib.dump(b,tmp,compress=3); tmp.replace(dest)
        print(f"  LOCO {u:02d} checkpoint: {time.perf_counter()-t:.1f}s",flush=True)
    paths=[cache/f"unknown_{u:02d}.joblib" for u in e.CLASSES]
    print(f"Development checkpoints: {sum(p.exists() for p in paths)}/12")
    if not all(p.exists() for p in paths):
        print("E18 DEVELOPMENT CHECKPOINT: COMPLETE"); return
    if (OUT/"freeze.json").exists():
        freeze=json.loads((OUT/"freeze.json").read_text())
        assert freeze["registration_sha256"]==rg
        for p in paths: assert e.sha(p)==freeze["models_sha256"][p.name]
        print("E18 DEVELOPMENT FREEZE: ALREADY VERIFIED"); return
    rows=[]; selections=[]
    for u,p in zip(e.CLASSES,paths):
        b=joblib.load(p); verify(b,u,rg,y,s)
        for mode,a in b["modes"].items():
            rows.extend(a["validation"])
            selections.append(dict(unknown_class=u,mode=mode,detector=a["selected"],reason=a["reason"]))
    df=pd.DataFrame(rows)
    assert len(df)==12*3*3*11*len(METHODS)
    assert not df.duplicated(["unknown_class","mode","subject_fold","proxy_unknown","detector"]).any()
    e.write_csv(OUT/"proxy_validation.csv",df)
    e.write_csv(OUT/"proxy_summary.csv",df.groupby(["mode","detector"],as_index=False)[list(METRICS)].mean())
    e.write_csv(OUT/"selected_methods.csv",pd.DataFrame(selections))
    e.write_json(OUT/"freeze.json",dict(registration_sha256=rg,models_sha256={p.name:e.sha(p) for p in paths},
                 selections_sha256=e.sha(OUT/"selected_methods.csv")))
    print(pd.DataFrame(selections).groupby(["mode","detector"]).size().to_string())
    print("E18 DEVELOPMENT FREEZE: PASS")


def test(raw,masks,reg):
    assert not (OUT/"test_summary.csv").exists(),"Test already completed"
    regfile=OUT/"registration.json"; assert json.loads(regfile.read_text())==reg
    rg=e.sha(regfile); fr=json.loads((OUT/"freeze.json").read_text())
    assert fr["registration_sha256"]==rg
    assert e.sha(OUT/"selected_methods.csv")==fr["selections_sha256"]
    assert set(fr["models_sha256"])=={f"unknown_{u:02d}.joblib" for u in e.CLASSES}
    for name,h in fr["models_sha256"].items(): assert e.sha(OUT/"model_cache"/name)==h
    _,y,s=e.load_split(raw,"train")
    xt,yt,st=e.load_split(raw,"test")
    assert not np.intersect1d(s,st).size
    rows=[]
    for u in e.CLASSES:
        b=joblib.load(OUT/"model_cache"/f"unknown_{u:02d}.joblib"); verify(b,u,rg,y,s)
        for mode,a in b["modes"].items():
            q=features(raw_score(a["base"],xt[:,masks[mode]],np.arange(len(yt))),a["reference"])
            for name in METHODS+("selected",):
                actual=a["selected"] if name=="selected" else name
                for target in TARGETS:
                    val=evaluate(q,yt,u,a["calibration"][actual],actual,a["models"].get(actual),target)
                    rows.append(dict(unknown_class=u,mode=mode,detector=name,
                                     actual_detector=actual,target=target,**val))
        print(f"Official LOCO {u:02d}: PASS",flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==12*3*9*3 and not df.duplicated(["unknown_class","mode","detector","target"]).any()
    e.write_csv(OUT/"test_loco_metrics.csv",df)
    summary=df.groupby(["mode","detector","target"],as_index=False)[list(METRICS)+["oof_acceptance"]].mean()
    e.write_csv(OUT/"test_summary.csv",summary)
    print(summary[np.isclose(summary.target,PRIMARY)].sort_values(["mode","open_macro_f1"],ascending=[True,False]).round(4).to_string(index=False))
    print("E18 OFFICIAL TEST: COMPLETE")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--phase",choices=["develop","test"],required=True)
    ap.add_argument("--only",nargs="+",type=int,default=list(e.CLASSES))
    a=ap.parse_args()
    assert len(set(a.only))==len(a.only) and set(a.only)<=set(e.CLASSES)
    raw=e.raw_root(); _,masks=e.corrected_mapping(pd.read_csv(e.MAPPING))
    reg=registration(raw)
    if a.phase=="develop": develop(raw,masks,reg,a.only)
    else:
        assert set(a.only)==set(e.CLASSES),"Test requires all LOCOs"
        test(raw,masks,reg)

if __name__=="__main__": main()
