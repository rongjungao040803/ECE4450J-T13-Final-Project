#!/usr/bin/env python3
"""E17: class prototypes versus exact nearest neighbors in frozen E15 PCA geometry.

Development uses only official Train and E15's frozen known-only OOF banks.
No classifier retraining. The PCA geometry is reconstructed on the same folds.
The final E15 trained geometry/classifiers are reused. Fixed exploratory grid.
Timing includes scaler, PCA, whitening, novelty scoring (not the classifier).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import e15_sensor_experts as e

E15 = e.OUT
OUT = e.EXT / "results/17_compact_prototypes"
TARGET = .95
COUNTS = (1, 4, 8, 16, 32)
RADIUS_SHRINK = 30
FAMILIES = ("lr", "mlp", "svm")
MODES = ("full", "accel", "gyro")
BANKS = {"full": "full_clean", "accel": "expert_accel", "gyro": "expert_gyro"}
SCENARIOS = {"full": "clean_full", "accel": "accel_only_expert", "gyro": "gyro_only_expert"}
METHODS = ("knn_01", "knn_09") + tuple(
    f"proto_{k:02d}_{norm}" for k in COUNTS for norm in ("raw", "radius")
)
CALS = ("global", "conditional", "confidence_max")
FIELDS = ("known_acceptance", "known_macro_acceptance", "unknown_recall",
          "closed_known_accuracy", "known_macro_f1", "open_macro_f1",
          "auroc", "oof_acceptance")
ROWS_PER_LOCO = len(MODES)*len(FAMILIES)*len(METHODS)*len(CALS)


def validate_e15(raw):
    reg = json.loads((E15/"registration.json").read_text())
    freeze = json.loads((E15/"freeze.json").read_text())
    assert reg["source_sha256"] == e.sha(Path(e.__file__))
    assert reg["mapping_sha256"] == e.sha(e.MAPPING)
    assert freeze["registration_sha256"] == e.sha(E15/"registration.json")
    assert freeze["feature_mapping_sha256"] == e.sha(E15/"feature_dependency_mapping.csv")
    for name, h in reg["train_sha256"].items():
        assert e.sha(raw/"Train"/name) == h, name
    assert set(freeze["models_sha256"]) == {f"unknown_{u:02d}.joblib" for u in e.CLASSES}
    for name, h in freeze["models_sha256"].items():
        assert e.sha(E15/"model_cache"/name) == h, name
    return reg, freeze


def registration(raw):
    reg, freeze = validate_e15(raw)
    return {
        "experiment": "compact class prototypes in E15 whitened PCA128 representation",
        "source_sha256": e.sha(Path(__file__)),
        "e15_source_sha256": e.sha(Path(e.__file__)),
        "e15_freeze_sha256": e.sha(E15/"freeze.json"),
        "e15_registration_sha256": e.sha(E15/"registration.json"),
        "train_sha256": reg["train_sha256"],
        "mapping_sha256": reg["mapping_sha256"],
        "modes": list(MODES), "classifiers": list(FAMILIES),
        "prototype_counts_per_class": list(COUNTS),
        "knn_orders": [1, 9],
        "radius_shrinkage": RADIUS_SHRINK,
        "kmeans": {"n_init": 1, "max_iter": 60, "tol": .001,
                   "seed": "42+100*k+class", "algorithm": "lloyd"},
        "target": TARGET, "calibrations": list(CALS),
        "methods": list(METHODS), "folds": 3,
        "note": "Fixed per-class K-means grid, cap by class fit support; "
                "protected historical E15 classifiers and geometry; no test labels for fitting/calibration. "
                "Exact kNN here is a new matched PCA-space control, not a reproduction of historical Part B. "
                "Official test previously examined; all comparisons exploratory."
    }


def geometry_only(x, y):
    # Match E15's PCA and covariance fit exactly; no redundant classifier fits.
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    pca = PCA(n_components=min(128,z.shape[1],len(z)-1),
              svd_solver="randomized",random_state=e.SEED)
    pg = e.fit_geometry(pca.fit_transform(z),y)
    return {"scaler":scaler,"pca":pca,"pg":pg}


def project(bundle, x):
    z = bundle["pca"].transform(bundle["scaler"].transform(x))
    return solve_triangular(bundle["pg"][0],z.T,lower=True,check_finite=False).T


def fit_reference(w,y,anchor):
    labels=np.unique(y)
    assert len(anchor)==len(labels) and len(w)>=9
    prototypes={}
    for k in COUNTS:
        centers,radii,counts=[],[],[]
        for j,c in enumerate(labels):
            v=w[y==c]
            n=len(v)
            # Use the exact E15 centroid for the one-prototype control.
            if k==1:
                cc=anchor[j:j+1]
                assignment=np.zeros(n,dtype=int)
            else:
                km=KMeans(n_clusters=min(k,n),n_init=1,max_iter=60,tol=.001,
                          random_state=e.SEED+100*k+int(c),algorithm="lloyd").fit(v)
                cc=km.cluster_centers_
                assignment=km.labels_
            class_var=float(np.mean(np.sum((v-v.mean(0))**2,axis=1)))
            floor=max(class_var*1e-8,1e-12)
            for i,center in enumerate(cc):
                pts=v[assignment==i]
                if not len(pts):
                    continue
                sse=float(np.sum((pts-center)**2))
                var=(sse+RADIUS_SHRINK*class_var)/(len(pts)+RADIUS_SHRINK)
                centers.append(center)
                radii.append(np.sqrt(max(var,floor)))
                counts.append(len(pts))
        C=np.stack(centers)
        R=np.asarray(radii)
        assert np.isfinite(C).all() and np.isfinite(R).all() and (R>0).all()
        assert sum(counts)==len(w)
        prototypes[k]={"centers":C,"radius":R,"count":np.asarray(counts)}
    nn=NearestNeighbors(n_neighbors=9,algorithm="brute",metric="euclidean",n_jobs=4).fit(w)
    return {"nn":nn,"reference_rows":len(w),"reference_bytes":int(w.nbytes),
            "prototypes":prototypes,"dimension":w.shape[1]}


def score_one(ref,w,name):
    if name.startswith("knn"):
        k=int(name[-2:])
        return ref["nn"].kneighbors(w,n_neighbors=k,return_distance=True)[0][:,-1]
    _,k,norm=name.split("_")
    proto=ref["prototypes"][int(k)]
    dist=cdist(w,proto["centers"],metric="euclidean")
    if norm=="radius":
        dist/=proto["radius"][None,:]
    return dist.min(1)


def all_scores(ref,w):
    nearest=ref["nn"].kneighbors(w,n_neighbors=9,return_distance=True)[0]
    out={"knn_01":nearest[:,0],"knn_09":nearest[:,-1]}
    for k in COUNTS:
        p=ref["prototypes"][k]
        dist=cdist(w,p["centers"],metric="euclidean")
        out[f"proto_{k:02d}_raw"]=dist.min(1)
        out[f"proto_{k:02d}_radius"]=(dist/p["radius"][None,:]).min(1)
    assert set(out)==set(METHODS)
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def verify_checkpoint(b,u,rg,y,s):
    assert b["unknown_class"]==u and b["registration_sha256"]==rg
    keep=np.flatnonzero(y!=u)
    assert np.array_equal(b["known_rows"],keep)
    assert np.array_equal(b["known_y"],y[keep])
    assert np.array_equal(b["known_subjects"],s[keep])
    assert set(b["oof"])==set(MODES)


def develop_one(x,y,s,u,masks,rg,old):
    keep=np.flatnonzero(y!=u)
    xx,yy,ss=x[keep],y[keep],s[keep]
    assert np.array_equal(old["known_rows"],keep)
    assert np.array_equal(old["known_y"],yy)
    assert np.array_equal(old["known_subjects"],ss)
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=e.SEED).split(xx,yy,ss))
    covered=np.zeros(len(yy),int)
    oof={mode:{name:np.full(len(yy),np.nan) for name in METHODS} for mode in MODES}
    audit=[]
    for fold,(tr,va) in enumerate(folds,1):
        assert not np.intersect1d(ss[tr],ss[va]).size
        assert np.array_equal(np.unique(yy[tr]),np.unique(yy))
        covered[va]+=1
        for mode in MODES:
            a=xx[tr][:,masks[mode]]
            geo=geometry_only(a,yy[tr])
            b=e.available_query(geo,xx[va],mode,mode,masks)
            w=project(geo,a)
            ref=fit_reference(w,yy[tr],geo["pg"][1])
            scores=all_scores(ref,project(geo,b))
            for name,value in scores.items():
                oof[mode][name][va]=value
            audit.append({"unknown_class":u,"fold":fold,"mode":mode,
                          "fit_rows":len(tr),"validation_rows":len(va),
                          "withheld_in_fit":int((yy[tr]==u).sum()),
                          "fit_subjects":",".join(map(str,sorted(np.unique(ss[tr])))),
                          "validation_subjects":",".join(map(str,sorted(np.unique(ss[va]))))})
        print(f"    fold {fold}/3 complete",flush=True)
    assert np.all(covered==1)
    parity=[]
    final={}
    for mode in MODES:
        bank=old["banks"][BANKS[mode]]
        ref=bank["lr"]["scores"]["pca"]
        value=oof[mode]["proto_01_raw"]
        np.testing.assert_allclose(ref,value,rtol=1e-6,atol=1e-6,
                                   err_msg=f"E15 PCA OOF parity {u} {mode}")
        parity.append({"unknown_class":u,"mode":mode,
                       "max_absolute_difference":float(np.max(np.abs(ref-value)))})
        # Exactly preserve original historical score for deterministic tie parity.
        oof[mode]["proto_01_raw"]=ref.copy()
        assert all(np.isfinite(v).all() for v in oof[mode].values())
        bundle=old["bundles"][mode]
        w=project(bundle,xx[:,masks[mode]])
        final[mode]=fit_reference(w,yy,bundle["pg"][1])
    return {"unknown_class":u,"registration_sha256":rg,
            "known_rows":keep,"known_y":yy,"known_subjects":ss,
            "oof":oof,"references":final,"audit":audit,"parity":parity}


def develop(raw,masks,reg,only):
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/"registration.json"
    if p.exists():
        assert json.loads(p.read_text())==reg,"Registration changed; preserve old output"
    else:
        assert not any(OUT.iterdir())
        e.write_json(p,reg)
    rg=e.sha(p)
    cache=OUT/"model_cache"
    cache.mkdir(exist_ok=True)
    x,y,s=e.load_split(raw,"train")
    for u in only:
        start=time.perf_counter()
        name=f"unknown_{u:02d}.joblib"
        dest=cache/name
        if dest.exists():
            b=joblib.load(dest)
            verify_checkpoint(b,u,rg,y,s)
            print(f"LOCO {u:02d}: valid checkpoint reused")
            del b
            continue
        print(f"DEVELOP LOCO {u:02d}",flush=True)
        old=joblib.load(E15/"model_cache"/name)
        b=develop_one(x,y,s,u,masks,rg,old)
        tmp=dest.with_suffix(".joblib.tmp")
        joblib.dump(b,tmp,compress=3)
        tmp.replace(dest)
        del old,b
        print(f"  E15 PCA OOF parity: PASS; checkpoint {time.perf_counter()-start:.1f}s",flush=True)
    paths=[cache/f"unknown_{u:02d}.joblib" for u in e.CLASSES]
    print(f"Development checkpoints: {sum(p.exists() for p in paths)}/12")
    if not all(p.exists() for p in paths):
        print("E17 DEVELOPMENT CHECKPOINT: COMPLETE")
        return
    if (OUT/"freeze.json").exists():
        print("E17 freeze already exists; no overwrite")
        return
    audit,parity,digests=[],[],{}
    for u,path in zip(e.CLASSES,paths):
        b=joblib.load(path)
        verify_checkpoint(b,u,rg,y,s)
        audit.extend(b["audit"]);parity.extend(b["parity"])
        digests[path.name]=e.sha(path)
        del b
    assert len(audit)==108 and len(parity)==36
    e.write_csv(OUT/"split_audit.csv",pd.DataFrame(audit))
    e.write_csv(OUT/"e15_pca_oof_parity.csv",pd.DataFrame(parity))
    e.write_json(OUT/"freeze.json",{"registration_sha256":rg,"models_sha256":digests,
                                    "oof_parity_sha256":e.sha(OUT/"e15_pca_oof_parity.csv")})
    print("E17 DEVELOPMENT FREEZE: PASS")


def evaluate_one(b,old,xt,yt,u,masks,repeats=3):
    rows,timing=[],[]
    rng=np.random.default_rng(e.SEED+u)
    for mode in MODES:
        bundle=old["bundles"][mode]
        q=e.available_query(bundle,xt,mode,mode,masks)
        ref=b["references"][mode]
        raw_families=e.score_bundle(bundle,q)
        scores=all_scores(ref,project(bundle,q))
        # Parity for the 1-centroid control, then use exact E15 values.
        raw_pca=raw_families["lr"]["scores"]["pca"]
        np.testing.assert_allclose(raw_pca,scores["proto_01_raw"],rtol=1e-8,atol=1e-8)
        scores["proto_01_raw"]=raw_pca
        for family in FAMILIES:
            ob=old["banks"][BANKS[mode]][family]
            tb=raw_families[family]
            op,tp=ob["pred"],tb["pred"]
            ca,ct=e.conditional(ob["scores"]["confidence"],tb["scores"]["confidence"],op,tp)
            for method in METHODS:
                o=b["oof"][mode][method]
                t=scores[method]
                if method=="proto_01_raw":
                    # OOF tie parity for all classifiers.
                    np.testing.assert_array_equal(o,ob["scores"]["pca"])
                a,z=e.conditional(o,t,op,tp)
                for calibration,cal,query in (("global",o,t),
                                               ("conditional",a,z),
                                               ("confidence_max",np.maximum(ca,a),np.maximum(ct,z))):
                    threshold=float(np.quantile(cal,TARGET))
                    reject=query>threshold
                    rows.append({"unknown_class":u,"mode":mode,"classifier":family,
                                 "detector":method,"calibration":calibration,"target":TARGET,
                                 "threshold":threshold,"oof_acceptance":float((cal<=threshold).mean()),
                                 **e.metrics(yt,tp,reject,query,u)})
        # True geometry-only timing: project from raw available features each run.
        # Classifier, fitting, and calibration excluded for all methods equally.
        def run(method):
            return score_one(ref,project(bundle,q),method)
        for method in METHODS:
            z=run(method)
            np.testing.assert_allclose(z,scores[method],rtol=1e-6,atol=1e-6)
        for repetition in range(repeats):
            for i in rng.permutation(len(METHODS)):
                method=METHODS[i]
                t0=time.perf_counter()
                z=run(method)
                elapsed=time.perf_counter()-t0
                np.testing.assert_allclose(z,scores[method],rtol=1e-6,atol=1e-6)
                if method.startswith("knn"):
                    n=ref["reference_rows"]
                    nbytes=ref["reference_bytes"]
                else:
                    _,k,norm=method.split("_")
                    p=ref["prototypes"][int(k)]
                    n=len(p["centers"])
                    nbytes=p["centers"].nbytes+(p["radius"].nbytes if norm=="radius" else 0)
                timing.append({"unknown_class":u,"mode":mode,"detector":method,
                               "repeat":repetition+1,"windows":len(q),
                               "seconds":elapsed,"reference_vectors":n,
                               "reference_array_bytes":int(nbytes),"dimension":ref["dimension"]})
    df=pd.DataFrame(rows)
    ti=pd.DataFrame(timing)
    assert len(df)==ROWS_PER_LOCO and len(ti)==3*len(METHODS)*repeats
    assert not df.duplicated(["unknown_class","mode","classifier","detector","calibration"]).any()
    return df,ti


def check_parity(df,refs):
    out=[]
    mapping={"global":"global_pca","conditional":"conditional_pca",
             "confidence_max":"max_confidence_pca"}
    keys=["unknown_class","classifier"]
    for mode in MODES:
        for cal,det in mapping.items():
            a=df[(df["mode"]==mode)&(df.detector=="proto_01_raw")&
                 (df.calibration==cal)].set_index(keys).sort_index()
            r=refs[(refs.scenario==SCENARIOS[mode])&(refs.detector==det)&
                   np.isclose(refs.target,TARGET)].set_index(keys).loc[a.index]
            assert a.index.is_unique and r.index.is_unique and len(a)==len(r)
            for metric in FIELDS:
                delta=(a[metric]-r[metric]).abs()
                assert delta.max()<1e-8,(mode,cal,metric,delta.max())
                out.append({"mode":mode,"calibration":cal,"metric":metric,
                            "max_absolute_difference":float(delta.max()),"rows":len(delta)})
    return pd.DataFrame(out)


def test(raw,masks,reg):
    p=OUT/"registration.json"
    assert json.loads(p.read_text())==reg
    f=json.loads((OUT/"freeze.json").read_text())
    assert f["registration_sha256"]==e.sha(p)
    assert f["oof_parity_sha256"]==e.sha(OUT/"e15_pca_oof_parity.csv")
    cache=OUT/"model_cache"
    assert set(f["models_sha256"])=={f"unknown_{u:02d}.joblib" for u in e.CLASSES}
    for name,h in f["models_sha256"].items():
        assert e.sha(cache/name)==h,name
    assert not (OUT/"test_summary.csv").exists(),"Test already completed"
    _,y,s=e.load_split(raw,"train")
    xt,yt,st=e.load_split(raw,"test")
    assert not np.intersect1d(s,st).size
    refs=pd.read_csv(E15/"test_loco_metrics.csv")
    checkpoints=OUT/"test_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    frames,times=[],[]
    for u in e.CLASSES:
        begin=time.perf_counter()
        name=f"unknown_{u:02d}.joblib"
        d=checkpoints/f"unknown_{u:02d}.csv"
        t=checkpoints/f"timing_{u:02d}.csv"
        r=checkpoints/f"unknown_{u:02d}.json"
        if d.exists() and t.exists() and r.exists():
            receipt=json.loads(r.read_text())
            assert receipt=={"freeze_sha256":e.sha(OUT/"freeze.json"),
                             "metrics_sha256":e.sha(d),"timing_sha256":e.sha(t)}
            df,ti=pd.read_csv(d),pd.read_csv(t)
            assert len(df)==ROWS_PER_LOCO and len(ti)==108
            check_parity(df,refs)
            print(f"TEST LOCO {u:02d}: checkpoint reused")
        else:
            b=joblib.load(cache/name)
            old=joblib.load(E15/"model_cache"/name)
            verify_checkpoint(b,u,f["registration_sha256"],y,s)
            df,ti=evaluate_one(b,old,xt,yt,u,masks)
            check_parity(df,refs)
            e.write_csv(d,df);e.write_csv(t,ti)
            e.write_json(r,{"freeze_sha256":e.sha(OUT/"freeze.json"),
                            "metrics_sha256":e.sha(d),"timing_sha256":e.sha(t)})
            del b,old
            print(f"TEST LOCO {u:02d}: {len(df)} rows; E15 parity PASS; {time.perf_counter()-begin:.1f}s",flush=True)
        frames.append(df);times.append(ti)
    df=pd.concat(frames,ignore_index=True)
    ti=pd.concat(times,ignore_index=True)
    assert len(df)==12*ROWS_PER_LOCO==3888
    assert len(ti)==1296
    e.write_csv(OUT/"e15_test_parity.csv",check_parity(df,refs))
    e.write_csv(OUT/"test_loco_metrics.csv",df)
    e.write_csv(OUT/"geometry_timing.csv",ti)
    keys=["mode","classifier","detector","calibration","target"]
    summary=df.groupby(keys,as_index=False)[list(FIELDS)].mean()
    e.write_csv(OUT/"test_summary.csv",summary)
    per=ti.groupby(["mode","detector","unknown_class"],as_index=False)[
        ["seconds","windows","reference_vectors","reference_array_bytes"]].median()
    ts=per.groupby(["mode","detector"],as_index=False)[
        ["seconds","windows","reference_vectors","reference_array_bytes"]].mean()
    baseline=ts[ts.detector=="knn_09"].set_index("mode")
    ts["speedup_vs_knn09"]=ts["mode"].map(baseline.seconds)/ts.seconds
    ts["reference_compression_vs_knn09"]=ts["mode"].map(baseline.reference_array_bytes)/ts.reference_array_bytes
    e.write_csv(OUT/"geometry_timing_summary.csv",ts)
    fields=["classifier","detector","calibration","known_acceptance",
            "known_macro_acceptance","unknown_recall","open_macro_f1","auroc"]
    for mode in MODES:
        z=summary[summary["mode"]==mode]
        print("\n"+mode.upper()+" - TOP OBSERVED F1 (exploratory)")
        print(z.sort_values("open_macro_f1",ascending=False)[fields].head(8).round(4).to_string(index=False))
        eligible=z[(z.known_acceptance>=.95)&(z.known_macro_acceptance>=.90)]
        print("\n"+mode.upper()+" - HIGHEST ELIGIBLE RECALL")
        print(eligible.sort_values("unknown_recall",ascending=False)[fields].head(8).round(4).to_string(index=False))
    print("\nGEOMETRY-ONLY TIMING AND REFERENCE STORAGE")
    print(ts.round(4).to_string(index=False))
    print("\nE17 E15 TEST PARITY: PASS")
    print("E17 TEST COVERAGE: 3888/3888 PASS")
    print("E17 TIMING COVERAGE: 1296/1296 PASS")
    print("E17 COMPLETE")


def self_test():
    rng=np.random.default_rng(42)
    y=np.tile(np.arange(1,5),30)
    s=np.repeat(np.arange(30),4)
    x=rng.normal(size=(len(y),18))+y[:,None]*rng.normal(size=18)
    masks={"full":np.arange(18),"accel":np.arange(10),"gyro":np.arange(10,16)}
    cfg={"lr_C":.1,"mlp":"mlp64","svm":"svm1"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old=e.develop_one(x,y,s,4,cfg,masks,"synthetic")
        b=develop_one(x,y,s,4,masks,"synthetic",old)
    yt=np.tile(np.arange(1,5),8)
    xt=rng.normal(size=(len(yt),18))+yt[:,None]*rng.normal(size=18)
    df,ti=evaluate_one(b,old,xt,yt,4,masks,repeats=1)
    ref=e.evaluate_one(old,xt,yt,4,masks)
    check_parity(df,ref)
    assert len(df)==324 and len(ti)==36
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()
    print("E17 SYNTHETIC SELF-TEST, E15 PARITY, TIMING: PASS")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",required=True,choices=["self-test","develop","test"])
    ap.add_argument("--only",type=int,nargs="+",choices=e.CLASSES,default=list(e.CLASSES))
    args=ap.parse_args()
    if args.phase=="self-test":
        self_test();return
    assert (e.ROOT/".git").exists(),"Run from project root"
    raw=e.raw_root()
    _,masks=e.corrected_mapping(pd.read_csv(e.MAPPING))
    reg=registration(raw)
    if args.phase=="develop":
        develop(raw,masks,reg,args.only)
    else:
        assert args.only==list(e.CLASSES)
        test(raw,masks,reg)

if __name__=="__main__":
    main()
