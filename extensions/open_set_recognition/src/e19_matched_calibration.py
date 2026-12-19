#!/usr/bin/env python3
"""E19: identify E18's cross-model threshold transfer weakness.

Reconstruct E18's three calibration members exactly, without accessing Test.
For each member, base model, meta model, rank reference and calibration subjects
are frozen together. Compare pooled vs member-matched thresholds on identical
predictions and scores. E18's frozen full-data model remains a separate control.
All official Test comparisons are exploratory; no Test-based selection.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import e18_learned_fusion as h
import e15_sensor_experts as e

E18 = h.OUT
OUT = e.EXT / "results/19_matched_calibration"
MODES = h.MODES
TARGETS = h.TARGETS
METHODS = h.METHODS
REPORT = METHODS + ("selected",)
METRICS = h.METRICS
POLICIES = ("e18_full_pooled", "split_pooled", "split_matched",
            "ensemble_bonferroni", "ensemble_adjusted_median")
PARITY_RTOL = 1e-6
PARITY_ATOL = 1e-6


def validate_e18(raw):
    reg = json.loads((E18/"registration.json").read_text())
    freeze = json.loads((E18/"freeze.json").read_text())
    assert reg == h.registration(raw), "E18 source/data registration mismatch"
    assert freeze["registration_sha256"] == e.sha(E18/"registration.json")
    assert freeze["selections_sha256"] == e.sha(E18/"selected_methods.csv")
    assert set(freeze["models_sha256"]) == {f"unknown_{u:02d}.joblib" for u in e.CLASSES}
    for name, digest in freeze["models_sha256"].items():
        assert e.sha(E18/"model_cache"/name) == digest, name
    return reg, freeze


def registration(raw):
    reg, freeze = validate_e18(raw)
    return dict(experiment="same-model calibration vs pooled cross-model transfer",
                source_sha256=e.sha(Path(__file__)),
                e18_source_sha256=e.sha(Path(h.__file__)),
                e15_source_sha256=e.sha(Path(e.__file__)),
                e18_registration_sha256=e.sha(E18/"registration.json"),
                e18_freeze_sha256=e.sha(E18/"freeze.json"),
                train_sha256=reg["train_sha256"], mapping_sha256=reg["mapping_sha256"],
                modes=list(MODES), targets=list(TARGETS), methods=list(REPORT),
                policies=list(POLICIES),
                protocol="Reconstruct exact E18 three subject-disjoint calibration members. "
                         "Every actual and proxy fit excludes actual withheld u. Member fit, "
                         "meta training and rank reference use only other two subject groups; "
                         "calibration uses known rows in the held-out group. No E19 tuning. "
                         "Compare member-matched and pooled thresholds on identical same-member "
                         "scores. Split metrics average three member results per LOCO. "
                         "E18 full model differs in training support and is a separate control.",
                ensemble="Same three members; upper-tail empirical p=(1+#cal>=score)/(n+1). "
                         "Bonferroni p=min(1,3*min(p)); adjusted median p=min(1,1.5*median(p)). "
                         "Reject p<=1-target. Known class is majority vote with smallest "
                         "class ID on three-way ties. Window and subject dependence precludes "
                         "a claimed distribution-free acceptance guarantee.",
                note="Official Test repeatedly examined; all E19 comparisons are exploratory. "
                     "Both calibration distribution and model support may differ across "
                     "subject groups; no external generalization claim.")


def make_singles(x,y,ix,u,p):
    singles={}
    for i in range(3):
        k=ix[i] if p is None else ix[i][y[ix[i]]!=p]
        assert not (y[k]==u).any()
        assert p is None or not (y[k]==p).any()
        assert len(np.unique(y[k])) == (11 if p is None else 10)
        base=h.fit_base(x[k],y[k])
        for j in range(3):
            if j!=i:
                singles[i,j]=h.raw_score(base,x[ix[j]],ix[j])
    return singles


def inner_bank(singles,y,p,g):
    a,b=[j for j in range(3) if j!=g]
    qa,qb=singles[b,a],singles[a,b]
    ra,rb=h.known(qa,y,p),h.known(qb,y,p)
    return h.join([h.features(qa,rb),h.features(qb,ra)]),h.join([ra,rb])


def cal_stats(cal,labels,threshold):
    accepted=cal<=threshold
    return float(accepted.mean()),float(np.mean([accepted[labels==c].mean() for c in np.unique(labels)]))


def build_mode(x,y,s,u,groups,mode,old):
    ix=[np.flatnonzero((y!=u)&np.isin(s,g)) for g in groups]
    assert np.array_equal(np.sort(np.concatenate(ix)),np.flatnonzero(y!=u))
    proxies=[p for p in e.CLASSES if p!=u]
    banks={}
    for p in proxies:
        singles=make_singles(x,y,ix,u,p)
        banks[p]={g:inner_bank(singles,y,p,g)[0] for g in range(3)}
        print(f"    {mode} proxy {p:02d}: inner banks complete",flush=True)
    actual=make_singles(x,y,ix,u,None)
    members=[]
    raw_rows=[]
    for g in range(3):
        a,b=[j for j in range(3) if j!=g]
        fitrows=np.r_[ix[a],ix[b]]
        calrows=ix[g]
        fit_subjects=np.unique(s[fitrows]); cal_subjects=np.unique(s[calrows])
        assert not np.intersect1d(fit_subjects,cal_subjects).size
        assert not np.intersect1d(fitrows,calrows).size
        assert not (y[fitrows]==u).any() and not (y[calrows]==u).any()
        train={p:banks[p][g] for p in proxies}
        for v in train.values():
            assert np.isin(v["rows"],fitrows).all()
            assert not np.isin(v["rows"],calrows).any()
        models={name:h.train_meta(train,y,name) for name in h.LEARNED}
        _,ref=inner_bank(actual,y,None,g)
        assert np.array_equal(np.sort(ref["rows"]),np.sort(fitrows))
        base=h.fit_base(x[fitrows],y[fitrows])
        raw=h.raw_score(base,x[calrows],calrows)
        q=h.features(raw,ref)
        cal={name:h.detector(q,name,models.get(name)) for name in METHODS}
        for v in cal.values(): assert np.isfinite(v).all() and len(v)==len(calrows)
        raw_rows.append(raw)
        members.append(dict(fold=g,base=base,reference=ref,models=models,cal=cal,
                            fit_rows=fitrows,cal_rows=calrows,
                            fit_subjects=fit_subjects,cal_subjects=cal_subjects))
    # E18 used exactly these outer calibration scores concatenated by fold.
    newref=h.join(raw_rows)
    assert np.array_equal(newref["rows"],old["reference"]["rows"])
    assert np.array_equal(newref["pred"],old["reference"]["pred"])
    np.testing.assert_allclose(newref["raw"],old["reference"]["raw"],rtol=PARITY_RTOL,atol=PARITY_ATOL)
    np.testing.assert_allclose(newref["extra"],old["reference"]["extra"],rtol=PARITY_RTOL,atol=PARITY_ATOL)
    parity=[]
    audit=[]
    for name in METHODS:
        pooled=np.concatenate([m["cal"][name] for m in members])
        original=old["calibration"][name]
        np.testing.assert_allclose(pooled,original,rtol=PARITY_RTOL,atol=PARITY_ATOL,
                                   err_msg=f"E18 calibration parity: {u} {mode} {name}")
        parity.append(dict(unknown_class=u,mode=mode,detector=name,n=len(pooled),
                           max_absolute_difference=float(np.max(np.abs(pooled-original)))))
        for target in TARGETS:
            pt=float(np.quantile(original,target))
            for m in members:
                v=m["cal"][name]; labels=y[m["cal_rows"]]
                mt=float(np.quantile(v,target))
                pk,pm=cal_stats(v,labels,pt)
                mk,mm=cal_stats(v,labels,mt)
                audit.append(dict(unknown_class=u,mode=mode,fold=m["fold"],detector=name,
                                  target=target,fit_samples=len(m["fit_rows"]),
                                  cal_samples=len(v),pooled_threshold=pt,matched_threshold=mt,
                                  threshold_delta=mt-pt,pooled_cal_acceptance=pk,
                                  matched_cal_acceptance=mk,pooled_cal_macro_acceptance=pm,
                                  matched_cal_macro_acceptance=mm,
                                  fit_subjects=",".join(map(str,m["fit_subjects"])),
                                  cal_subjects=",".join(map(str,m["cal_subjects"]))))
    print(f"    {mode}: E18 calibration and raw reference parity PASS",flush=True)
    return dict(members=members,parity=parity,audit=audit,selected=old["selected"])


def verify(b,u,rg,y,s,old):
    assert b["u"]==u and b["registration_sha256"]==rg
    assert set(b["modes"])==set(MODES)
    groups=[np.asarray(g) for g in b["subject_groups"]]
    assert b["subject_groups"]==old["subject_groups"]
    for mode,a in b["modes"].items():
        assert a["selected"]==old["modes"][mode]["selected"]
        assert len(a["members"])==3 and len(a["parity"])==len(METHODS)
        assert len(a["audit"])==3*len(METHODS)*len(TARGETS)
        for g,m in enumerate(a["members"]):
            assert m["fold"]==g
            cal=np.flatnonzero((y!=u)&np.isin(s,groups[g]))
            assert np.array_equal(m["cal_rows"],cal)
            fit=np.flatnonzero((y!=u)&~np.isin(s,groups[g]))
            assert np.array_equal(np.sort(m["fit_rows"]),fit)
            assert set(m["cal"])==set(METHODS) and set(m["models"])==set(h.LEARNED)
    return True


def old_checkpoint(u):
    return joblib.load(E18/"model_cache"/f"unknown_{u:02d}.joblib")


def develop(raw,masks,reg,only):
    OUT.mkdir(parents=True,exist_ok=True)
    regfile=OUT/"registration.json"
    if regfile.exists():
        assert json.loads(regfile.read_text())==reg,"Registration changed"
    else:
        assert not any(OUT.iterdir()),"Unregistered existing results"
        e.write_json(regfile,reg)
    rg=e.sha(regfile)
    cache=OUT/"model_cache"; cache.mkdir(exist_ok=True)
    x,y,s=e.load_split(raw,"train")
    for u in only:
        dest=cache/f"unknown_{u:02d}.joblib"
        old=old_checkpoint(u)
        if dest.exists():
            verify(joblib.load(dest),u,rg,y,s,old)
            print(f"LOCO {u:02d}: checkpoint reused",flush=True)
            continue
        start=time.perf_counter()
        groups=[np.asarray(g) for g in old["subject_groups"]]
        print(f"DEVELOP LOCO {u:02d}: exact E18 subject groups",flush=True)
        modes={}
        for mode in MODES:
            modes[mode]=build_mode(x[:,masks[mode]],y,s,u,groups,mode,old["modes"][mode])
        b=dict(u=u,registration_sha256=rg,subject_groups=old["subject_groups"],modes=modes)
        verify(b,u,rg,y,s,old)
        tmp=dest.with_suffix(".joblib.tmp"); joblib.dump(b,tmp,compress=3); tmp.replace(dest)
        print(f"  LOCO {u:02d}: checkpoint saved in {time.perf_counter()-start:.1f}s",flush=True)
    paths=[cache/f"unknown_{u:02d}.joblib" for u in e.CLASSES]
    print(f"Development checkpoints: {sum(p.exists() for p in paths)}/12")
    if not all(p.exists() for p in paths):
        print("E19 DEVELOPMENT CHECKPOINT: COMPLETE"); return
    if (OUT/"freeze.json").exists():
        fr=json.loads((OUT/"freeze.json").read_text())
        assert fr["registration_sha256"]==rg
        for p in paths: assert e.sha(p)==fr["models_sha256"][p.name]
        print("E19 DEVELOPMENT FREEZE: ALREADY VERIFIED"); return
    parity=[]; audit=[]
    for u,p in zip(e.CLASSES,paths):
        b=joblib.load(p); verify(b,u,rg,y,s,old_checkpoint(u))
        for a in b["modes"].values():
            parity.extend(a["parity"]); audit.extend(a["audit"])
    pdpar=pd.DataFrame(parity); pda=pd.DataFrame(audit)
    assert len(pdpar)==12*3*len(METHODS)
    assert len(pda)==12*3*3*len(METHODS)*len(TARGETS)
    e.write_csv(OUT/"e18_calibration_parity.csv",pdpar)
    e.write_csv(OUT/"calibration_audit.csv",pda)
    pda["pooled_cal_abs_error"]=(pda.pooled_cal_acceptance-pda.target).abs()
    pda["matched_cal_abs_error"]=(pda.matched_cal_acceptance-pda.target).abs()
    cs=pda.groupby(["mode","detector","target"],as_index=False)[["pooled_cal_abs_error","matched_cal_abs_error",
                               "pooled_cal_acceptance","matched_cal_acceptance",
                               "pooled_cal_macro_acceptance","matched_cal_macro_acceptance"]].mean()
    e.write_csv(OUT/"calibration_summary.csv",cs)
    e.write_json(OUT/"freeze.json",dict(registration_sha256=rg,
                 models_sha256={p.name:e.sha(p) for p in paths},
                 parity_sha256=e.sha(OUT/"e18_calibration_parity.csv"),
                 audit_sha256=e.sha(OUT/"calibration_audit.csv")))
    print("Maximum E18 calibration difference:",pdpar.max_absolute_difference.max())
    print(cs[np.isclose(cs.target,.95)].round(4).to_string(index=False))
    print("E19 DEVELOPMENT FREEZE: PASS")


def tail_p(cal,score):
    sorted_cal=np.sort(cal)
    n=len(sorted_cal)
    # Ties count conservatively as at least as novel as the query.
    return (1+n-np.searchsorted(sorted_cal,score,side="left"))/(n+1)


def vote(pred):
    # Stack (members, rows); smallest class ID wins ties.
    classes=np.unique(pred)
    votes=np.stack([(pred==c).sum(0) for c in classes],axis=1)
    return classes[votes.argmax(1)]


def evaluate_mode(u,mode,a,old,x,y):
    # Reproduce old full model scores, then score each split member exactly once.
    full=h.features(h.raw_score(old["base"],x,np.arange(len(y))),old["reference"])
    queries=[h.features(h.raw_score(m["base"],x,np.arange(len(y))),m["reference"]) for m in a["members"]]
    preds=np.stack([q["pred"] for q in queries])
    consensus=vote(preds)
    rows=[]
    for name in REPORT:
        actual=old["selected"] if name=="selected" else name
        original=old["calibration"][actual]
        fscore=h.detector(full,actual,old["models"].get(actual))
        scores=[h.detector(q,actual,m["models"].get(actual)) for q,m in zip(queries,a["members"])]
        calls=[m["cal"][actual] for m in a["members"]]
        ps=np.stack([tail_p(c,v) for c,v in zip(calls,scores)])
        pb=np.minimum(1.,3*ps.min(0))
        pm=np.minimum(1.,1.5*np.median(ps,axis=0))
        for target in TARGETS:
            common=dict(unknown_class=u,mode=mode,detector=name,actual_detector=actual,target=target)
            pt=float(np.quantile(original,target))
            rows.append(dict(**common,policy="e18_full_pooled",fold=-1,threshold=pt,
                             **e.metrics(y,full["pred"],fscore>pt,fscore,u)))
            for g,(q,v,c) in enumerate(zip(queries,scores,calls)):
                mt=float(np.quantile(c,target))
                for policy,threshold in (("split_pooled",pt),("split_matched",mt)):
                    rows.append(dict(**common,policy=policy,fold=g,threshold=threshold,
                                     **e.metrics(y,q["pred"],v>threshold,v,u)))
            for policy,pvalue in (("ensemble_bonferroni",pb),("ensemble_adjusted_median",pm)):
                # Small tolerance prevents numerical mismatch at decimal target boundaries.
                alpha=round(1-target,12)
                rows.append(dict(**common,policy=policy,fold=-1,threshold=alpha,
                                 **e.metrics(y,consensus,pvalue<=alpha,1-pvalue,u)))
    assert len(rows)==len(REPORT)*len(TARGETS)*9
    return rows


def test(raw,masks,reg):
    assert not (OUT/"test_summary.csv").exists(),"Test already completed"
    regfile=OUT/"registration.json"; assert json.loads(regfile.read_text())==reg
    fr=json.loads((OUT/"freeze.json").read_text())
    rg=e.sha(regfile); assert fr["registration_sha256"]==rg
    assert e.sha(OUT/"e18_calibration_parity.csv")==fr["parity_sha256"]
    assert e.sha(OUT/"calibration_audit.csv")==fr["audit_sha256"]
    assert set(fr["models_sha256"])=={f"unknown_{u:02d}.joblib" for u in e.CLASSES}
    for name,digest in fr["models_sha256"].items(): assert e.sha(OUT/"model_cache"/name)==digest
    _,y,s=e.load_split(raw,"train")
    xt,yt,st=e.load_split(raw,"test")
    assert not np.intersect1d(s,st).size
    allrows=[]
    for u in e.CLASSES:
        old=old_checkpoint(u)
        b=joblib.load(OUT/"model_cache"/f"unknown_{u:02d}.joblib")
        verify(b,u,rg,y,s,old)
        for mode in MODES:
            allrows.extend(evaluate_mode(u,mode,b["modes"][mode],old["modes"][mode],xt[:,masks[mode]],yt))
        print(f"Official LOCO {u:02d}: PASS",flush=True)
    df=pd.DataFrame(allrows)
    keys=["unknown_class","mode","detector","target","policy","fold"]
    assert len(df)==12*3*len(REPORT)*len(TARGETS)*9 and not df.duplicated(keys).any()
    # Verify old test results as a true historical anchor (not for selection).
    k=["unknown_class","mode","detector","target"]
    anchor=df[df.policy=="e18_full_pooled"].set_index(k).sort_index()
    historical=pd.read_csv(E18/"test_loco_metrics.csv").set_index(k).sort_index()
    assert anchor.index.equals(historical.index)
    parity=[]
    for metric in METRICS+("threshold",):
        np.testing.assert_allclose(anchor[metric],historical[metric],rtol=PARITY_RTOL,atol=PARITY_ATOL)
        parity.append(dict(metric=metric,max_absolute_difference=float(np.max(np.abs(anchor[metric]-historical[metric])))))
    # Isolate calibration effects: paired same-member, same-score deltas.
    kp=k+["fold"]
    pp=df[df.policy=="split_pooled"].set_index(kp).sort_index()
    mm=df[df.policy=="split_matched"].set_index(kp).sort_index()
    assert pp.index.equals(mm.index)
    for invariant in ("auroc","closed_known_accuracy"):
        np.testing.assert_array_equal(pp[invariant],mm[invariant])
    delta=(mm[list(METRICS)]-pp[list(METRICS)]).reset_index()
    assert len(delta)==12*3*len(REPORT)*len(TARGETS)*3
    # First average split members within each actual LOCO, then macro over LOCO.
    loco=df.groupby(k+["policy"],as_index=False)[list(METRICS)].mean()
    assert len(loco)==12*3*len(REPORT)*len(TARGETS)*len(POLICIES)
    summary=loco.groupby(["mode","detector","target","policy"],as_index=False)[list(METRICS)].mean()
    ds=delta.groupby(["mode","detector","target"],as_index=False)[list(METRICS)].mean()
    e.write_csv(OUT/"test_member_metrics.csv",df)
    e.write_csv(OUT/"test_loco_metrics.csv",loco)
    e.write_csv(OUT/"test_e18_anchor_parity.csv",pd.DataFrame(parity))
    e.write_csv(OUT/"test_paired_calibration_deltas.csv",delta)
    e.write_csv(OUT/"test_paired_delta_summary.csv",ds)
    e.write_csv(OUT/"test_summary.csv",summary)
    print("Historical E18 metric parity: PASS")
    print("Matched-vs-pooled same-score AUROC and closed-classification parity: PASS")
    cols=["mode","detector","policy","known_acceptance","known_macro_acceptance",
          "unknown_recall","open_macro_f1","auroc"]
    print("\nE19 95% TARGET: original vs split pooled vs split matched")
    print(summary[np.isclose(summary.target,.95)&summary.policy.isin(POLICIES[:3])]
          .sort_values(["mode","detector","policy"])[cols].round(4).to_string(index=False))
    print("\nE19 MATCHED MINUS POOLED: same fitted models, 95% target")
    print(ds[np.isclose(ds.target,.95)][["mode","detector","known_acceptance",
          "known_macro_acceptance","unknown_recall","open_macro_f1"]].round(4).to_string(index=False))
    print("\nE19 ELIGIBLE AT ANY REGISTERED TARGET (observed KA>=.95, macro KA>=.90)")
    for mode in MODES:
        z=summary[(summary["mode"]==mode)&(summary.known_acceptance>=.95)&(summary.known_macro_acceptance>=.90)]
        print(z.sort_values("unknown_recall",ascending=False)[["target"]+cols].head(8).round(4).to_string(index=False))
    print(f"Test rows: {len(df)}; LOCO summaries: {len(loco)}; paired comparisons: {len(delta)}")
    print("E19 OFFICIAL TEST: COMPLETE")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--phase",choices=["develop","test"],required=True)
    ap.add_argument("--only",nargs="+",type=int,default=list(e.CLASSES))
    a=ap.parse_args()
    assert len(a.only)==len(set(a.only)) and set(a.only)<=set(e.CLASSES)
    raw=e.raw_root(); _,masks=e.corrected_mapping(pd.read_csv(e.MAPPING))
    reg=registration(raw)
    if a.phase=="develop": develop(raw,masks,reg,a.only)
    else:
        assert set(a.only)==set(e.CLASSES),"Test requires all 12 LOCOs"
        test(raw,masks,reg)

if __name__=="__main__": main()
