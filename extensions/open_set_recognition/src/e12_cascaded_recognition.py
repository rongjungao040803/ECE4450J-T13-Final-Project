#!/usr/bin/env python3
"""E12: registered two-stage open-set recognition, nested development and frozen test.

Run from repository root with E8/E10/E11 source files in the same src directory.
Development reads official Train only. New output directory; pair-level resume.
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import e10_optimized_fusion as e10
import e11_final_robustness as e11

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
OUT = EXT / "results/12_cascaded_recognition"
CLASSES = tuple(range(1,13))
PAIRS = tuple(itertools.combinations(CLASSES,2))
TARGETS = (.90,.95,.98)
PRIMARY = .95
SEED = 42
RAW_KEYS = ("msp","entropy","knn","pca_128")
STAGES = ("entropy_rank","knn_rank","pca_rank")
ANCHORS = ("msp_raw","entropy_conditional","knn_raw","e8_knn_conditional_percentile","pca_128_raw")
FAMILIES = {
    "S1_entropy_knn":("entropy_rank","knn_rank"),
    "S2_knn_entropy":("knn_rank","entropy_rank"),
    "S3_entropy_pca":("entropy_rank","pca_rank"),
    "S4_knn_pca":("knn_rank","pca_rank"),
}
ACCEPT_QUANTILES = (.50,.75,.85)
EARLY_REJECT_SHARES = (0.,.25,.50)
FIELDS = ("known_acceptance","known_macro_acceptance","unknown_recall","known_macro_f1",
          "known_only_macro_f1","open_macro_f1","auroc","secondary_invocation",
          "known_secondary_invocation","unknown_secondary_invocation",
          "early_acceptance","early_rejection")
MIN_KA = .94
MIN_MACRO_KA = .90
F1_TOL = .01
MIN_RECALL_GAIN = .005
MAX_DEFER = .60


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def atomic_csv(path,df):
    tmp=path.with_suffix(path.suffix+".tmp")
    df.to_csv(tmp,index=False)
    tmp.replace(path)


def specs():
    d={
        "msp_raw":dict(kind="single",score="msp"),
        "entropy_conditional":dict(kind="single",score="entropy_rank"),
        "knn_raw":dict(kind="single",score="knn"),
        "e8_knn_conditional_percentile":dict(kind="single",score="knn_rank"),
        "pca_128_raw":dict(kind="single",score="pca_128"),
    }
    for a,b in [("entropy_rank","knn_rank"),("entropy_rank","pca_rank"),("knn_rank","pca_rank")]:
        for op in ("mean","max"):
            name=f"always_{a}_{b}_{op}"
            d[name]=dict(kind="fusion",first=a,second=b,operator=op)
    for family,(a,b) in FAMILIES.items():
        for lo,share in itertools.product(ACCEPT_QUANTILES,EARLY_REJECT_SHARES):
            name=f"{family}_lo{int(lo*100):02d}_early{int(share*100):02d}"
            d[name]=dict(kind="cascade",family=family,first=a,second=b,lo=lo,share=share)
    return d

SPECS=specs()
FUSIONS=[k for k,v in SPECS.items() if v["kind"]=="fusion"]
CASCADES=[k for k,v in SPECS.items() if v["kind"]=="cascade"]


def e8_rank_factory():
    return e11.get_e8_percentile()


def rank_one(name,cal,cp,q,pred,rank8):
    if name=="entropy_rank":
        return e10.class_rank(cal["entropy"],cp,q,pred)
    if name=="knn_rank":
        return rank8(cal["knn"],cp,q,pred)
    if name=="pca_rank":
        return e10.percentile(cal["pca_128"],q)
    raise KeyError(name)


def raw_name(stage):
    return {"entropy_rank":"entropy","knn_rank":"knn","pca_rank":"pca_128"}[stage]


def banks(cal,cp,query,pred,rank8):
    c={k:cal[k] for k in RAW_KEYS}
    q={k:query[k] for k in RAW_KEYS}
    for stage in STAGES:
        key=raw_name(stage)
        c[stage]=rank_one(stage,cal,cp,cal[key],cp,rank8)
        q[stage]=rank_one(stage,cal,cp,query[key],pred,rank8)
    return c,q


def budget(n,target):
    return int(math.floor((1-target)*n+1e-9))


def threshold_for_budget(values,k):
    """Strict > threshold rejects at most k calibration examples (conservative ties)."""
    v=np.asarray(values,float)
    if not len(v) or k<=0:
        return float(v.max()) if len(v) else math.inf
    if k>=len(v):
        return -math.inf
    return float(np.partition(v,len(v)-k-1)[len(v)-k-1])


def calibrate(rule,cal,target):
    kind=rule["kind"]
    if kind=="single":
        return dict(t=float(np.quantile(cal[rule["score"]],target)))
    if kind=="fusion":
        a,b=cal[rule["first"]],cal[rule["second"]]
        score=(a+b)/2 if rule["operator"]=="mean" else np.maximum(a,b)
        return dict(t=threshold_for_budget(score,budget(len(score),target)))
    a,b=cal[rule["first"]],cal[rule["second"]]
    n=len(a); k=budget(n,target)
    lo=float(np.quantile(a,rule["lo"]))
    early_budget=int(math.floor(k*rule["share"]))
    hi=threshold_for_budget(a,early_budget) if early_budget>0 else math.inf
    # Guard even pathological tied distributions: never overlap accept and reject.
    hi=max(lo,hi)
    early=(a>hi)
    route=(a>lo)&~early
    remaining=k-int(early.sum())
    assert remaining>=0
    t=threshold_for_budget(b[route],remaining)
    return dict(lo=lo,hi=hi,t=t)


def apply_rule(rule,policy,query):
    kind=rule["kind"]
    if kind=="single":
        score=query[rule["score"]]
        n=len(score)
        return score>policy["t"],np.zeros(n,bool),np.zeros(n,bool),np.zeros(n,bool),score
    a,b=query[rule["first"]],query[rule["second"]]
    if kind=="fusion":
        score=(a+b)/2 if rule["operator"]=="mean" else np.maximum(a,b)
        n=len(a)
        return score>policy["t"],np.ones(n,bool),np.zeros(n,bool),np.zeros(n,bool),score
    accept=a<=policy["lo"]
    early=a>policy["hi"]
    route=~(accept|early)
    assert not (accept&early).any()
    reject=early|(route&(b>policy["t"]))
    # This is an explicitly target-specific score ordered by route outcome tier.
    # AUROC is secondary; operating-point metrics are the primary comparison.
    score=np.where(accept,a,np.where(early,3+a,1+b))
    return reject,route,accept,early,score


def calibration_and_apply(rule,cal,q,target):
    policy=calibrate(rule,cal,target)
    r=apply_rule(rule,policy,cal)
    # Linear quantiles reproduce historic single-detector definitions.
    # Integer budget is enforced for cascades and calibrated always-run controls.
    if rule["kind"]!="single":
        assert int(r[0].sum())<=budget(len(r[0]),target)
    return policy,apply_rule(rule,policy,q),float((~r[0]).mean())


def measures(y,pred,result,unknown):
    rejected,deferred,early_accept,early_reject,score=result
    k=y!=unknown
    assert k.any() and (~k).any()
    labels=np.unique(y[k])
    truth=np.where(k,y,0)
    prediction=np.where(rejected,0,pred)
    return dict(
        known_acceptance=float((~rejected[k]).mean()),
        known_macro_acceptance=float(np.mean([(~rejected[y==c]).mean() for c in labels])),
        unknown_recall=float(rejected[~k].mean()),
        known_macro_f1=float(f1_score(truth,prediction,labels=labels,average="macro",zero_division=0)),
        known_only_macro_f1=float(f1_score(y[k],prediction[k],labels=labels,average="macro",zero_division=0)),
        open_macro_f1=float(f1_score(truth,prediction,labels=np.r_[0,labels],average="macro",zero_division=0)),
        auroc=float(roc_auc_score(~k,score)),
        secondary_invocation=float(deferred.mean()),
        known_secondary_invocation=float(deferred[k].mean()),
        unknown_secondary_invocation=float(deferred[~k].mean()),
        early_acceptance=float(early_accept.mean()),
        early_rejection=float(early_reject.mean()))


def group_folds(rows,y,s,seed,classes):
    """Only known rows enter stratification. Retry solely for fit-class coverage."""
    rows=np.sort(np.asarray(rows,int))
    for offset in range(40):
        sg=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed+offset)
        folds=[(rows[tr],rows[va]) for tr,va in sg.split(rows,y[rows],groups=s[rows])]
        if all(np.array_equal(np.unique(y[tr]),classes) for tr,_ in folds):
            assert np.array_equal(np.sort(np.concatenate([va for _,va in folds])),rows)
            for tr,va in folds:
                assert len(np.intersect1d(s[tr],s[va]))==0
            return folds,seed+offset
    raise RuntimeError("Could not make subject folds with every reference class in training")


def fit_pca128(x,y,scaler=None):
    scaler=StandardScaler().fit(x) if scaler is None else scaler
    z=scaler.transform(x)
    pca=PCA(n_components=128,svd_solver="full").fit(z)
    c,cov=e10.residual_cov(pca.transform(z),y)
    l=cholesky(cov,lower=True)
    cw=solve_triangular(l,c.T,lower=True,check_finite=False).T
    return scaler,pca,l,cw


def score_pca128(bundle,q):
    scaler,pca,l,cw=bundle
    z=pca.transform(scaler.transform(q))
    w=solve_triangular(l,z.T,lower=True,check_finite=False).T
    return cdist(w,cw,metric="euclidean").min(axis=1)


def lr_probabilities(classifier,scaler,q):
    p=classifier.predict_proba(scaler.transform(q))
    pred=classifier.classes_[p.argmax(axis=1)]
    return pred,dict(msp=1-p.max(axis=1),entropy=-np.sum(p*np.log(np.clip(p,1e-15,1)),axis=1))


def fit_score(x,y,s,tr,va,pair,ns,settings):
    """Fit once per unordered pair and score both directional gate settings."""
    assert not np.isin(y[tr],pair).any()
    assert not np.intersect1d(s[tr],s[va]).size
    scaler=StandardScaler().fit(x[tr])
    lr=LogisticRegression(C=e10.PROXY_C,solver="lbfgs",max_iter=2000,random_state=SEED).fit(scaler.transform(x[tr]),y[tr])
    assert np.all(lr.n_iter_<lr.max_iter),"Proxy LR failed to converge"
    pred,shared=lr_probabilities(lr,scaler,x[va])
    shared["pca_128"]=score_pca128(fit_pca128(x[tr],y[tr],scaler),x[va])
    aux=any(ns["needs_pca"](settings[u]) for u in pair)
    ref=ns["fit_reference"](x[tr],y[tr],s[tr],lda_shrinkage=.05,pca_components=48,fit_auxiliary=aux)
    evidence=ns["query"](ref,x[va]) if aux else ns["reference_features"](ref,x[va])
    scores={u:{**shared,"knn":ns["score_gate_features"](evidence,settings[u])} for u in pair}
    assert all(np.isfinite(v).all() for raw in scores.values() for v in raw.values())
    return pred,scores


def nested_pair(x,y,s,pair,ns,settings,rank8):
    known_rows=np.flatnonzero(~np.isin(y,pair))
    classes=np.unique(y[known_rows])
    assert len(classes)==10
    outer_folds,outer_seed=group_folds(known_rows,y,s,SEED,classes)
    evaluation={u:[] for u in pair}
    audit=[]
    for oi,(outer_tr,outer_va_known) in enumerate(outer_folds,1):
        outer_tr=np.sort(outer_tr)
        eval_subjects=np.unique(s[outer_va_known])
        query=np.flatnonzero(np.isin(s,eval_subjects))
        assert not np.intersect1d(s[outer_tr],eval_subjects).size
        inner_folds,inner_seed=group_folds(outer_tr,y,s,SEED+100+oi,classes)
        cp=np.full(len(outer_tr),-1,int)
        scores={u:{k:np.full(len(outer_tr),np.nan) for k in RAW_KEYS} for u in pair}
        inner_audit=[]
        for ii,(it,iv) in enumerate(inner_folds,1):
            assert not np.intersect1d(s[it],eval_subjects).size
            assert not np.intersect1d(s[iv],eval_subjects).size
            ip,raw=fit_score(x,y,s,it,iv,pair,ns,settings)
            pos=np.searchsorted(outer_tr,iv)
            assert np.array_equal(outer_tr[pos],iv) and np.all(cp[pos]<0)
            cp[pos]=ip
            for u in pair:
                for k in RAW_KEYS:
                    scores[u][k][pos]=raw[u][k]
            inner_audit.append(dict(fold=ii,fit_subjects=np.unique(s[it]).tolist(),
                                    calibration_subjects=np.unique(s[iv]).tolist(),
                                    fit_windows=len(it),calibration_windows=len(iv),
                                    fit_class_support={str(c):int((y[it]==c).sum()) for c in classes}))
        assert np.all(cp>0)
        assert not np.isin(cp,pair).any()
        assert all(np.isfinite(a).all() for raw in scores.values() for a in raw.values())
        pred,raw=fit_score(x,y,s,outer_tr,query,pair,ns,settings)
        for u in pair:
            mask=y[query]!=u
            q={k:v[mask] for k,v in raw[u].items()}
            cal,qb=banks(scores[u],cp,q,pred[mask],rank8)
            outputs={}
            cal_acc={}
            for name,rule in SPECS.items():
                _,outputs[name],cal_acc[name]=calibration_and_apply(rule,cal,qb,PRIMARY)
            evaluation[u].append((query[mask],pred[mask],outputs,cal_acc))
        audit.append(dict(outer_fold=oi,outer_seed=outer_seed,inner_seed=inner_seed,
                          fit_subjects=np.unique(s[outer_tr]).tolist(),evaluation_subjects=eval_subjects.tolist(),
                          fit_windows=len(outer_tr),evaluation_windows=len(query),inner=inner_audit))
        print(f"    nested fold {oi}/3: {len(outer_tr)} known fit/calibration, {len(query)} evaluation windows",flush=True)
    records=[]
    for u,p in (pair,pair[::-1]):
        vals=evaluation[u]
        rows=np.concatenate([v[0] for v in vals])
        preds=np.concatenate([v[1] for v in vals])
        assert np.array_equal(np.sort(rows),np.flatnonzero(y!=u))
        for name in SPECS:
            r=tuple(np.concatenate([v[2][name][i] for v in vals]) for i in range(5))
            records.append(dict(outer_unknown=u,proxy_unknown=p,candidate=name,
                                oof_calibration_acceptance=float(np.mean([v[3][name] for v in vals])),
                                **measures(y[rows],preds,r,p)))
    return records,audit


def source_registration():
    raw=e10.raw_root()
    files=[Path(__file__),Path(e10.__file__),Path(e11.__file__),EXT/"src/e08_knn_calibration.py",
           EXT/"results/08_knn_calibration/run_config.json",
           EXT/"configs/e06_feature_robustness.json"]
    return dict(
        experiment="E12 nested cascade; official test previously explored",
        source_sha256={p.name:sha(p) for p in files},
        train_sha256={f:sha(raw/"Train"/f) for f in ("X_train.txt","y_train.txt","subject_id_train.txt")},
        notebook_sha256=e10.sha(e10.git_file(e10.NOTEBOOK)),
        gate_settings_sha256=e10.sha(e10.git_file(e10.SETTINGS_FILE)),
        baseline_ref=e10.BASE,seed=SEED,outer_groups=3,inner_groups=3,
        pairs=[list(p) for p in PAIRS],candidates=SPECS,primary_target=PRIMARY,targets=list(TARGETS),
        proxy_lr_C=e10.PROXY_C,
        selection=dict(min_known_acceptance=MIN_KA,min_macro_known_acceptance=MIN_MACRO_KA,
                       f1_tolerance=F1_TOL,min_recall_gain=MIN_RECALL_GAIN,max_secondary_invocation=MAX_DEFER,
                       reference="best individual by proxy open_macro_f1, then unknown recall",
                       primary="maximize mean proxy unknown recall subject to constraints; fallback reference",
                       family="best feasible family; otherwise highest proxy F1 within family and mark infeasible",
                       always_run="best feasible fusion, otherwise highest proxy F1"),
        note="Historical B gate settings fixed per outer LOCO; proxy models use fixed C=.1; no official Test read in development. Historical design informed by prior Test findings.")


def selection_for_group(group):
    avg=group.groupby("candidate",as_index=False)[list(FIELDS)].mean()
    avg=avg.set_index("candidate",drop=False)
    def best_f1(rows):
        return rows.reset_index(drop=True).sort_values(["open_macro_f1","unknown_recall","candidate"],ascending=[False,False,True]).iloc[0]
    def best_recall(rows):
        return rows.reset_index(drop=True).sort_values(["unknown_recall","open_macro_f1","secondary_invocation","candidate"],ascending=[False,False,True,True]).iloc[0]
    ref=best_f1(avg.loc[list(ANCHORS)])
    feasible=(avg.known_acceptance>=MIN_KA)&(avg.known_macro_acceptance>=MIN_MACRO_KA)&(avg.open_macro_f1>=ref.open_macro_f1-F1_TOL)
    cf=feasible&(avg.secondary_invocation<=MAX_DEFER)
    chosen={"selected_single":(ref,"reference")}
    pool=avg.loc[CASCADES]
    actual=pool.loc[cf.loc[CASCADES]]
    gain=actual[actual.unknown_recall>=ref.unknown_recall+MIN_RECALL_GAIN]
    chosen["selected_cascade"]=(best_recall(gain),"constraints_and_gain_met") if len(gain) else (ref,"fallback_single_no_feasible_gain")
    chosen["best_actual_cascade"]=(best_recall(actual),"constraints_met") if len(actual) else (best_f1(pool),"no_feasible_cascade")
    for family in FAMILIES:
        names=[n for n in CASCADES if SPECS[n]["family"]==family]
        f=avg.loc[names]
        good=f.loc[cf.loc[names]]
        chosen[family]=(best_recall(good),"constraints_met") if len(good) else (best_f1(f),"no_feasible_family")
    fp=avg.loc[FUSIONS]
    good=fp.loc[feasible.loc[FUSIONS]]
    chosen["selected_fusion"]=(best_recall(good),"constraints_met") if len(good) else (best_f1(fp),"no_feasible_fusion")
    return avg.reset_index(drop=True),chosen


def develop(out,max_pairs):
    out.mkdir(parents=True,exist_ok=True)
    config=source_registration()
    path=out/"registration.json"
    if path.exists():
        assert json.loads(path.read_text())==config,"E12 registration/source changed; do not resume"
    else:
        assert not any(out.iterdir()),"Output directory not empty"
        atomic_json(path,config)
    if (out/"selection_freeze.json").exists():
        verify_freeze(out)
        print("E12 DEVELOPMENT ALREADY COMPLETE. Frozen choices preserved.")
        return
    cache=out/"pair_checkpoints"; cache.mkdir(exist_ok=True)
    rank8=e8_rank_factory()
    x,y,s=e10.load_split(e10.raw_root(),"train")
    ns=e10.get_b_functions(e10.git_file(e10.NOTEBOOK))
    settings=e10.read_settings(e10.git_file(e10.SETTINGS_FILE))
    regsha=sha(path)
    start=time.perf_counter(); newly=0; done=[]
    print(f"E12 DEVELOPMENT: {len(PAIRS)} pairs, 3x(3 inner+1 outer) fits per pair; {len(SPECS)} candidates")
    print("Official Test is not accessed in development.",flush=True)
    for index,pair in enumerate(PAIRS,1):
        dest=cache/f"pair_{pair[0]:02d}_{pair[1]:02d}.json"
        if dest.exists():
            saved=json.loads(dest.read_text())
            assert saved["registration_sha256"]==regsha and saved["pair"]==list(pair)
            assert len(saved["metrics"])==2*len(SPECS)
            done.append(saved)
            continue
        if max_pairs is not None and newly>=max_pairs:
            continue
        begin=time.perf_counter()
        print(f"  pair {index:02d}/{len(PAIRS)}: {pair}",flush=True)
        records,audit=nested_pair(x,y,s,pair,ns,settings,rank8)
        saved=dict(registration_sha256=regsha,pair=list(pair),metrics=records,split_audit=audit,
                   elapsed_seconds=time.perf_counter()-begin)
        atomic_json(dest,saved)
        done.append(saved); newly+=1
        print(f"    checkpoint saved in {saved['elapsed_seconds']:.1f}s",flush=True)
    print(f"Pairs complete: {len(done)}/{len(PAIRS)}; new this run: {newly}")
    if len(done)!=len(PAIRS):
        print("E12 DEVELOPMENT CHECKPOINT: COMPLETE. Resume with --phase develop (without --max-pairs).")
        return
    proxy=pd.DataFrame([r for p in done for r in p["metrics"]])
    assert len(proxy)==132*len(SPECS)
    assert not proxy.duplicated(["outer_unknown","proxy_unknown","candidate"]).any()
    assert (proxy.groupby(["outer_unknown","candidate"]).size()==11).all()
    summaries=[]; choices=[]; stability=[]
    for u in CLASSES:
        f=proxy[proxy.outer_unknown==u]
        avg,selected=selection_for_group(f)
        summaries.append(avg.assign(outer_unknown=u))
        for label,(row,status) in selected.items():
            choices.append(dict(outer_unknown=u,detector=label,candidate=row.candidate,
                                selection_status=status,**{k:float(row[k]) for k in FIELDS}))
        # Leave one proxy activity's evaluation out of the choice. This is a
        # stability diagnostic within development, not a new independent test.
        for p in sorted(set(f.proxy_unknown)):
            _,tmp=selection_for_group(f[f.proxy_unknown!=p])
            choice,status=tmp["selected_cascade"]
            row=f[(f.proxy_unknown==p)&(f.candidate==choice.candidate)].iloc[0]
            stability.append(dict(outer_unknown=u,heldout_proxy=p,candidate=choice.candidate,
                                  selection_status=status,
                                  matches_full_choice=choice.candidate==selected["selected_cascade"][0].candidate,
                                  **{k:float(row[k]) for k in FIELDS}))
    atomic_csv(out/"proxy_metrics.csv",proxy)
    atomic_csv(out/"proxy_summary.csv",pd.concat(summaries,ignore_index=True))
    atomic_csv(out/"selected_rules.csv",pd.DataFrame(choices))
    atomic_csv(out/"proxy_selection_stability.csv",pd.DataFrame(stability))
    atomic_json(out/"selection_freeze.json",{f:sha(out/f) for f in
          ("registration.json","proxy_metrics.csv","proxy_summary.csv","selected_rules.csv","proxy_selection_stability.csv")})
    selected=pd.DataFrame(choices)
    print("\nFROZEN PRIMARY CASCADE SELECTIONS")
    print(selected[selected.detector=="selected_cascade"][["outer_unknown","candidate","selection_status","known_acceptance","unknown_recall","open_macro_f1","secondary_invocation"]].round(4).to_string(index=False))
    print(f"Current invocation elapsed: {time.perf_counter()-start:.1f}s")
    print("E12 DEVELOPMENT: COMPLETE")
    print("E12 SELECTION FREEZE: PASS")


def verify_freeze(out):
    frozen=json.loads((out/"selection_freeze.json").read_text())
    for f,h in frozen.items():
        assert sha(out/f)==h,f"Frozen artifact changed: {f}"
    assert json.loads((out/"registration.json").read_text())==source_registration()
    chosen=pd.read_csv(out/"selected_rules.csv")
    assert len(chosen)==12*8 and not chosen.duplicated(["outer_unknown","detector"]).any()
    assert set(chosen.candidate)<=set(SPECS)
    return chosen


def eval_choices(chosen,u):
    out={k:k for k in list(ANCHORS)+FUSIONS}
    out.update({r.detector:r.candidate for r in chosen[chosen.outer_unknown==u].itertuples()})
    assert len(out)==19
    return out


def finite_policy(p):
    return {k:(float(v) if np.isfinite(v) else ("+inf" if v>0 else "-inf")) for k,v in p.items()}


def compare_anchors(u,records,refs):
    # Compare all existing single-detector anchors to their actual historical
    # HAPT reference, not merely to rounded terminal summary values.
    check={"msp_raw":(refs[0],"msp_raw"),"entropy_conditional":(refs[0],"entropy_conditional"),
           "knn_raw":(refs[0],"knn_raw"),"pca_128_raw":(refs[0],"pca_128_raw"),
           "e8_knn_conditional_percentile":(refs[1],"knn_conditional_percentile")}
    audit=[]
    for r in records:
        if r["detector"] not in check: continue
        ref,name=check[r["detector"]]
        field="method" if r["detector"]=="e8_knn_conditional_percentile" else "detector"
        row=ref[(ref.unknown_class==u)&(ref[field]==name)&np.isclose(ref.target,r["target"])].iloc[0]
        for metric in FIELDS[:7]:
            diff=abs(r[metric]-float(row[metric]))
            assert diff<=1e-8,(u,r["detector"],r["target"],metric,diff)
            audit.append(dict(unknown_class=u,detector=r["detector"],target=r["target"],metric=metric,absolute_difference=diff))
    return audit


def official_test(out):
    chosen=verify_freeze(out)
    dest=out/"test_summary.csv"
    if dest.exists(): raise FileExistsError("Official test completed; preserve it")
    raw=e10.raw_root(); rank8=e8_rank_factory()
    x,y,s=e10.load_split(raw,"train")
    xt,yt,st=e10.load_split(raw,"test")
    assert not np.intersect1d(s,st).size
    refs=(pd.read_csv(EXT/"results/10_optimized_fusion/test_loco_metrics_harmonized.csv"),
          pd.read_csv(EXT/"results/08_knn_calibration/loco_metrics.csv"))
    rows=[]; routing=[]; audits=[]; thresholds=[]
    for u in CLASSES:
        print(f"  Official LOCO {u:02d}",flush=True)
        op,tp,raw_o,raw_t,_=e10.outer_scores(u,x,y,s,xt,yt,st)
        cal,q=banks(raw_o,op,raw_t,tp,rank8)
        loco=[]
        for label,name in eval_choices(chosen,u).items():
            rule=SPECS[name]
            for target in TARGETS:
                p,r,ka=calibration_and_apply(rule,cal,q,target)
                loco.append(dict(unknown_class=u,detector=label,candidate=name,target=target,
                                 oof_known_acceptance=ka,**measures(yt,tp,r,u)))
                thresholds.append(dict(unknown_class=u,detector=label,candidate=name,target=target,**finite_policy(p)))
                if target==PRIMARY:
                    reject,route,accept,early,_=r
                    for c in CLASSES:
                        ix=yt==c
                        routing.append(dict(unknown_class=u,true_activity=c,detector=label,candidate=name,
                                            support=int(ix.sum()),rejected=int(reject[ix].sum()),deferred=int(route[ix].sum()),
                                            early_accepted=int(accept[ix].sum()),early_rejected=int(early[ix].sum()),
                                            accepted_correct=int((~reject[ix]&(tp[ix]==yt[ix])).sum())))
        audits.extend(compare_anchors(u,loco,refs))
        rows.extend(loco)
        print("    Existing E8/E10 anchor parity: PASS",flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==12*19*3
    assert not df.duplicated(["unknown_class","detector","target"]).any()
    atomic_csv(out/"test_loco_metrics.csv",df)
    atomic_csv(out/"test_routing_by_activity.csv",pd.DataFrame(routing))
    atomic_csv(out/"test_calibration_thresholds.csv",pd.DataFrame(thresholds))
    atomic_csv(out/"test_anchor_parity.csv",pd.DataFrame(audits))
    summary=df.groupby(["detector","target"],as_index=False)[list(FIELDS)+["oof_known_acceptance"]].mean()
    atomic_csv(dest,summary)
    print("\nE12 OFFICIAL TEST (95% TARGET)")
    print(summary[np.isclose(summary.target,PRIMARY)].sort_values("unknown_recall",ascending=False)[["detector","known_acceptance","known_macro_acceptance","unknown_recall","open_macro_f1","secondary_invocation"]].round(4).to_string(index=False))
    print("E12 OFFICIAL TEST: COMPLETE")


def final_score_functions(u,x,y,s,ns,settings):
    known=y!=u
    model=joblib.load(e10.A/f"unknown_{u:02d}_final.joblib")["lr"]
    scaler=model.named_steps["standardscaler"]
    lr=model.named_steps["logisticregression"]
    setting=settings[u]; aux=ns["needs_pca"](setting)
    ref=ns["fit_reference"](x[known],y[known],s[known],lda_shrinkage=.05,pca_components=48,fit_auxiliary=aux)
    geo=fit_pca128(x[known],y[known])
    def knn(q):
        ev=ns["query"](ref,q) if aux else ns["reference_features"](ref,q)
        return ns["score_gate_features"](ev,setting)
    def classify(q):
        return lr_probabilities(lr,scaler,q)
    def full(q):
        pred,r=classify(q)
        return pred,{**r,"knn":knn(q),"pca_128":score_pca128(geo,q)}
    return scaler,classify,knn,lambda q:score_pca128(geo,q),full


def timed_cascade(rule,policy,q,raw_o,op,rank8,classify,knn,pca,lazy):
    pred,initial=classify(q)
    def stage_rank(stage,ix):
        if not len(ix): return np.empty(0)
        key=raw_name(stage)
        r=initial[key][ix] if key=="entropy" else (knn(q[ix]) if key=="knn" else pca(q[ix]))
        return rank_one(stage,raw_o,op,r,pred[ix],rank8)
    allix=np.arange(len(q)); a=stage_rank(rule["first"],allix)
    early=a>policy["hi"]; accept=a<=policy["lo"]; route=~(early|accept)
    if lazy:
        idx=np.flatnonzero(route); b=stage_rank(rule["second"],idx)
        reject=early.copy(); reject[idx]=b>policy["t"]
    else:
        b=stage_rank(rule["second"],allix)
        reject=early|(route&(b>policy["t"]))
    return pred,reject,route


def robustness(out):
    chosen=verify_freeze(out)
    clean=pd.read_csv(out/"test_loco_metrics.csv")
    clean=clean[np.isclose(clean.target,PRIMARY)]
    dest=out/"robustness_summary.csv"
    if dest.exists():raise FileExistsError("Robustness completed; preserve it")
    raw=e10.raw_root(); rank8=e8_rank_factory()
    x,y,s=e10.load_split(raw,"train"); xt,yt,st=e10.load_split(raw,"test")
    assert not np.intersect1d(s,st).size
    ns=e10.get_b_functions(e10.git_file(e10.NOTEBOOK)); settings=e10.read_settings(e10.git_file(e10.SETTINGS_FILE))
    conditions,masks=e11.conditions_and_masks()
    # Freeze policies using clean known OOF only. No corruption recalibration.
    checkpoint=out/"robustness_checkpoints"; checkpoint.mkdir(exist_ok=True)
    config_sha=sha(out/"selection_freeze.json")
    rows=[]; timing=[]; audits=[]
    for u in CLASSES:
        cp=checkpoint/f"loco_{u:02d}.json"
        if cp.exists():
            saved=json.loads(cp.read_text())
            assert saved["selection_sha256"]==config_sha
            rows+=saved["metrics"];timing+=saved["timing"];audits+=saved["audit"]
            print(f"  LOCO {u:02d} checkpoint reused",flush=True);continue
        begin=time.perf_counter()
        print(f"  Robustness LOCO {u:02d}",flush=True)
        op,tp,raw_o,raw_expected,_=e10.outer_scores(u,x,y,s,xt,yt,st)
        scaler,classify,knn,pca,full=final_score_functions(u,x,y,s,ns,settings)
        zt=scaler.transform(xt)
        pred,raw_clean=full(xt)
        np.testing.assert_array_equal(pred,tp)
        for k in RAW_KEYS:
            np.testing.assert_allclose(raw_clean[k],raw_expected[k],atol=1e-4,rtol=0,err_msg=f"LOCO {u} {k}")
        cal,q=banks(raw_o,op,raw_clean,pred,rank8)
        choice=eval_choices(chosen,u)
        policies={k:calibrate(SPECS[v],cal,PRIMARY) for k,v in choice.items()}
        local=[]; la=[]; lt=[]
        for i,(condition,severity,seed) in enumerate(conditions,1):
            if condition=="clean":
                p,r=pred,raw_clean
            else:
                corrupted=scaler.inverse_transform(e11.corrupt(zt,condition,severity,seed,masks))
                p,r=full(corrupted)
            _,qb=banks(raw_o,op,r,p,rank8)
            for label,name in choice.items():
                rr=apply_rule(SPECS[name],policies[label],qb)
                m=measures(yt,p,rr,u)
                if condition=="clean":
                    ref=clean[(clean.unknown_class==u)&(clean.detector==label)].iloc[0]
                    for field in FIELDS:
                        diff=abs(m[field]-float(ref[field]))
                        assert diff<=1e-8,(u,label,field,diff)
                        la.append(dict(unknown_class=u,detector=label,metric=field,absolute_difference=diff))
                local.append(dict(unknown_class=u,detector=label,candidate=name,target=PRIMARY,
                                  condition=condition,severity=severity,seed=seed,**m))
            if i%10==0 or i==len(conditions):print(f"    {i}/{len(conditions)} conditions",flush=True)
        # Actual batched conditional scoring vs eager scoring of the SAME rule.
        # Same classifier, reference fits, raw test inputs, warm-up and outputs.
        for label in ("selected_cascade","best_actual_cascade"):
            name=choice[label]; rule=SPECS[name]
            if rule["kind"]!="cascade":
                continue
            policy=policies[label]
            expected=apply_rule(rule,policy,q)
            for lazy in (True,False):
                p,r,route=timed_cascade(rule,policy,xt,raw_o,op,rank8,classify,knn,pca,lazy)
                np.testing.assert_array_equal(p,pred)
                np.testing.assert_array_equal(r,expected[0])
                np.testing.assert_array_equal(route,expected[1])
            for repeat in range(3):
                for lazy in ((True,False) if repeat%2==0 else (False,True)):
                    t0=time.perf_counter()
                    p,r,route=timed_cascade(rule,policy,xt,raw_o,op,rank8,classify,knn,pca,lazy)
                    elapsed=time.perf_counter()-t0
                    np.testing.assert_array_equal(r,expected[0])
                    lt.append(dict(unknown_class=u,detector=label,candidate=name,repeat=repeat+1,
                                   execution="lazy" if lazy else "eager",windows=len(xt),
                                   secondary_scored=int(route.sum()) if lazy else len(xt),
                                   seconds=elapsed))
        saved={"selection_sha256":config_sha,"metrics":local,"timing":lt,"audit":la}
        atomic_json(cp,saved)
        rows+=local;timing+=lt;audits+=la
        print(f"    LOCO elapsed {time.perf_counter()-begin:.1f}s",flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==12*38*19
    assert not df.duplicated(["unknown_class","detector","condition","severity","seed"]).any()
    atomic_csv(out/"robustness_loco_metrics.csv",df)
    atomic_csv(out/"robustness_clean_parity.csv",pd.DataFrame(audits))
    per=df.groupby(["unknown_class","detector","condition","severity"],as_index=False)[list(FIELDS)].mean()
    summary=per.groupby(["detector","condition","severity"],as_index=False)[list(FIELDS)].mean()
    atomic_csv(dest,summary)
    tf=pd.DataFrame(timing)
    atomic_csv(out/"timing_batched.csv",tf)
    if len(tf):
        ts=tf.groupby(["detector","unknown_class","execution"],as_index=False)[["seconds","secondary_scored","windows"]].median()
        atomic_csv(out/"timing_batched_summary.csv",ts)
        print("\nBATCHED TIMING (median of 3, then mean across available LOCO folds)")
        print(ts.groupby(["detector","execution"])[["seconds","secondary_scored","windows"]].mean().round(4).to_string())
    keep=summary.detector.isin(["selected_cascade","best_actual_cascade","selected_single","selected_fusion","entropy_conditional","e8_knn_conditional_percentile","pca_128_raw"])
    print("\nE12 ROBUSTNESS OPEN MACRO F1")
    print(summary[keep].pivot(index="detector",columns=["condition","severity"],values="open_macro_f1").round(4).to_string())
    print("E12 ROBUSTNESS AND TIMING: COMPLETE")


def self_test():
    rng=np.random.default_rng(42)
    n=1001
    raw={k:rng.random(n) for k in set(RAW_KEYS)|set(STAGES)}
    q={k:rng.random(211) for k in raw}
    for name,rule in SPECS.items():
        for target in TARGETS:
            p,r,ka=calibration_and_apply(rule,raw,q,target)
            if rule["kind"]=="cascade":
                assert np.array_equal(r[1],~(r[2]|r[3]))
                assert not (r[2]&r[0]).any()
                assert not (r[3]&~r[0]).any()
                assert ka>=target-1e-12
    # Ties and no early-reject share must obey the joint rejection budget.
    for rule in [SPECS[k] for k in CASCADES]:
        cal={k:np.ones(101)*.5 for k in rule.values() if isinstance(k,str) and k.endswith("_rank")}
        p,r,ka=calibration_and_apply(rule,cal,cal,.95)
        assert ka>=.95
    print(f"E12 SELF TEST: PASS ({len(SPECS)} candidates, all three targets)")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",required=True,choices=["self-test","develop","test","robustness"])
    parser.add_argument("--max-pairs",type=int,default=None)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    if args.phase=="self-test":
        self_test();return
    if not (ROOT/".git").exists():raise RuntimeError("Run from project repository root")
    out=args.out.resolve()
    assert out.is_relative_to(EXT.resolve()) and out.name.startswith("12_"),"Use a new E12 extension directory"
    if args.max_pairs is not None:
        assert args.phase=="develop" and args.max_pairs>0
    if args.phase=="develop":develop(out,args.max_pairs)
    elif args.phase=="test":official_test(out)
    else:robustness(out)


if __name__=="__main__":
    main()
