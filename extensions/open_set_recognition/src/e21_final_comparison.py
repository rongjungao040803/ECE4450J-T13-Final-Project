#!/usr/bin/env python3
"""E21 final synthesis: frozen decisions, historical parity, subject clusters.

Execute from repository root. No model/hyperparameter selection or test
recalibration. E12's historical geometric scores are deterministically
reconstructed by its original helper. All official-test conclusions are
exploratory because the same test set informed earlier extension designs.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import e15_sensor_experts as e15
import e17_compact_prototypes as e17
import e18_learned_fusion as e18
import e19_matched_calibration as e19
import e12_cascaded_recognition as e12
import e13_nonlinear as e13

ROOT=e15.ROOT
EXT=e15.EXT
RES=EXT/"results"
OUT=RES/"21_final_comparison"
CLASSES=tuple(range(1,13))
TARGETS=(.90,.95,.98)
MODES=("full","accel","gyro")
PRIMARY=.95
N_BOOT=2000
SEED=20261218
NAMES={0:"Unknown",1:"Walking",2:"Walking Upstairs",3:"Walking Downstairs",
       4:"Sitting",5:"Standing",6:"Laying",7:"Stand to Sit",8:"Sit to Stand",
       9:"Sit to Lie",10:"Lie to Sit",11:"Stand to Lie",12:"Lie to Stand"}
M=("known_acceptance","known_macro_acceptance","unknown_recall",
   "known_macro_f1","open_macro_f1","auroc")
BM=M[:-1]
BASE={"A":"logistic_regression","B":"pooled_knn_lr","C":"one_class_svm"}
E0=RES/"00_baseline_verification/recomputed_loco_metrics.csv"
E12=e12.OUT/"test_loco_metrics.csv"
E14=RES/"14_nonlinear_hybrids/loco_metrics.csv"
E15=e15.OUT/"test_loco_metrics.csv"
E17=e17.OUT/"test_loco_metrics.csv"
E18=e18.OUT/"test_loco_metrics.csv"
E19=e19.OUT/"test_loco_metrics.csv"
# Historical fixed shortlist. These are not claims of independently validated winners.
CASCADE_LABELS=("e8_knn_conditional_percentile","entropy_conditional",
    "pca_128_raw","S1_entropy_knn","S2_knn_entropy","S3_entropy_pca",
    "always_entropy_rank_knn_rank_max","selected_cascade","selected_fusion")
E19_SPECS=(("max_entropy_proto4","ensemble_adjusted_median"),
    ("max_entropy_proto4","ensemble_bonferroni"),
    ("max_entropy_knn9","ensemble_adjusted_median"),
    ("knn_raw","ensemble_bonferroni"),
    ("entropy_conditional","ensemble_adjusted_median"))
# Fixed coverage and explicit provenance. E20 was not executed.
COVERAGE=(
 ("E0","00_baseline_verification/recomputed_loco_metrics.csv",108),
 ("E1","01_detector_complementarity/combination_by_activity.csv",324),
 ("E2","02_alternative_novelty_scores/loco_metrics.csv",180),
 ("E3","03_class_conditional_calibration/all_loco_metrics.csv",540),
 ("E4.1","04_hybrid_recognition/hybrid_loco_metrics.csv",216),
 ("E4.2","04_hybrid_recognition/fusion_loco_metrics.csv",900),
 ("E5","05_multiple_unknown_activities/pair_metrics.csv",144),
 ("E6","06_sensor_robustness/loco_metrics.csv",8208),
 ("E7","07_final_synthesis/completeness_audit.csv",8),
 ("E8","08_knn_calibration/loco_metrics.csv",288),
 ("E9","09_robust_geometry/loco_metrics.csv",6804),
 ("E10","10_optimized_fusion/test_loco_metrics_harmonized.csv",360),
 ("E11","11_final_robustness/combined_loco_metrics.csv",6840),
 ("E12","12_cascaded_recognition/test_loco_metrics.csv",684),
 ("E13","13_nonlinear_representation/test_loco_metrics.csv",252),
 ("E14","14_nonlinear_hybrids/loco_metrics.csv",9936),
 ("E15","15_sensor_experts/test_loco_metrics.csv",4536),
 ("E16","16_corruption_aware/test_loco_metrics.csv",27360),
 ("E17","17_compact_prototypes/test_loco_metrics.csv",3888),
 ("E18","18_learned_fusion/test_loco_metrics.csv",972),
 ("E19","19_matched_calibration/test_member_metrics.csv",8748))
# All compatible single-unknown historical clean tables; macro acceptance may
# be absent in early experiments. Keep those rows but do not impute eligibility.
CATALOG=(
 ("E2","02_alternative_novelty_scores/loco_metrics.csv",("score","calibration"),None),
 ("E3","03_class_conditional_calibration/all_loco_metrics.csv",("score","calibration"),None),
 ("E4.1","04_hybrid_recognition/hybrid_loco_metrics.csv",("method",),None),
 ("E4.2","04_hybrid_recognition/fusion_loco_metrics.csv",("method",),None),
 ("E8","08_knn_calibration/loco_metrics.csv",("method",),None),
 ("E9","09_robust_geometry/seed_averaged_loco_metrics.csv",("detector",),("condition","clean")),
 ("E10","10_optimized_fusion/test_loco_metrics_harmonized.csv",("detector",),None),
 ("E12","12_cascaded_recognition/test_loco_metrics.csv",("detector",),None),
 ("E13","13_nonlinear_representation/test_loco_metrics.csv",("detector",),None),
 ("E14","14_nonlinear_hybrids/loco_metrics.csv",("classifier","detector","calibration"),None),
 ("E15","15_sensor_experts/test_loco_metrics.csv",("scenario","classifier","detector"),None),
 ("E16","16_corruption_aware/test_loco_metrics.csv",("condition","training","calibration","classifier","detector"),None),
 ("E17","17_compact_prototypes/test_loco_metrics.csv",("mode","classifier","detector","calibration"),None),
 ("E18","18_learned_fusion/test_loco_metrics.csv",("mode","detector"),None),
 ("E19","19_matched_calibration/test_loco_metrics.csv",("mode","detector","policy"),None))
EVIDENCE=(
 ("multiple_unknown","05_multiple_unknown_activities/summary.csv"),
 ("original_feature_corruption","06_sensor_robustness/summary.csv"),
 ("pca_corruption","09_robust_geometry/summary.csv"),
 ("final_corruption","11_final_robustness/robustness_summary.csv"),
 ("cascade_corruption","12_cascaded_recognition/robustness_summary.csv"),
 ("cascade_runtime","12_cascaded_recognition/timing_batched_summary.csv"),
 ("sensor_experts","15_sensor_experts/test_summary.csv"),
 ("augmented_corruption","16_corruption_aware/test_summary.csv"),
 ("expert_vs_unified","16_corruption_aware/expert_comparison.csv"),
 ("prototype_geometry_runtime_storage","17_compact_prototypes/geometry_timing_summary.csv"),
 ("learned_proxy_validation","18_learned_fusion/proxy_summary.csv"),
 ("calibration_effect","19_matched_calibration/test_paired_delta_summary.csv"))


def sha(p): return e15.sha(p)
def jload(p): return json.loads(p.read_text())
def csv(p): return pd.read_csv(p)
def write(p,d): e15.write_csv(p,d)
def writej(p,d): e15.write_json(p,d)


def verify_models(directory,source,raw):
    reg=jload(directory/"registration.json")
    freeze=jload(directory/"freeze.json")
    assert reg["source_sha256"]==sha(Path(source.__file__)),directory
    assert freeze["registration_sha256"]==sha(directory/"registration.json")
    for name,digest in reg["train_sha256"].items():
        assert sha(raw/"Train"/name)==digest
    assert set(freeze["models_sha256"])=={f"unknown_{u:02d}.joblib" for u in CLASSES}
    for name,digest in freeze["models_sha256"].items():
        assert sha(directory/"model_cache"/name)==digest,(directory,name)
    return reg,freeze


def registrations(raw):
    c=e12.verify_freeze(e12.OUT)
    a,b=e17.validate_e15(raw)
    r17,f17=verify_models(e17.OUT,e17,raw)
    assert r17["e15_freeze_sha256"]==sha(e15.OUT/"freeze.json")
    assert r17["e15_source_sha256"]==sha(Path(e15.__file__))
    assert r17["e15_registration_sha256"]==sha(e15.OUT/"registration.json")
    assert r17["mapping_sha256"]==sha(e15.MAPPING)
    assert f17["oof_parity_sha256"]==sha(e17.OUT/"e15_pca_oof_parity.csv")
    r18,f18=e19.validate_e18(raw)
    r19,f19=verify_models(e19.OUT,e19,raw)
    assert r19["e18_freeze_sha256"]==sha(e18.OUT/"freeze.json")
    assert r19["e18_registration_sha256"]==sha(e18.OUT/"registration.json")
    assert r19["e18_source_sha256"]==sha(Path(e18.__file__))
    assert r19["e15_source_sha256"]==sha(Path(e15.__file__))
    assert r19["mapping_sha256"]==sha(e15.MAPPING)
    assert f19["parity_sha256"]==sha(e19.OUT/"e18_calibration_parity.csv")
    assert f19["audit_sha256"]==sha(e19.OUT/"calibration_audit.csv")
    f13=jload(e13.OUT/"freeze.json")
    assert f13["source_sha"]==sha(Path(e13.__file__))
    assert set(f13["models"])=={f"unknown_{u:02d}.joblib" for u in CLASSES}
    for n,d in f13["models"].items(): assert sha(e13.OUT/n)==d
    paths={RES/p for _,p,_ in COVERAGE}
    paths.update(RES/p for _,p,_,_ in CATALOG)
    paths.update(RES/p for _,p in EVIDENCE if (RES/p).is_file())
    paths.update([E0,E12,E14,E15,E17,E18,E19,
                  e12.OUT/"selection_freeze.json",e13.OUT/"freeze.json",
                  e15.OUT/"freeze.json",e17.OUT/"freeze.json",
                  e18.OUT/"freeze.json",e19.OUT/"freeze.json",
                  e15.MAPPING,Path(e12.__file__),Path(e13.__file__),Path(e15.__file__),
                  Path(e17.__file__),Path(e18.__file__),Path(e19.__file__)])
    reg=dict(experiment="frozen comparative evaluation; no new model tuning",
             source_sha256=sha(Path(__file__)), historical_sha256={
                 str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
             data_sha256={f"{split}/{f}":sha(raw/split/f)
                 for split in ("Train","Test")
                 for f in (f"X_{split.lower()}.txt",f"y_{split.lower()}.txt",f"subject_id_{split.lower()}.txt")},
             targets=list(TARGETS),primary=PRIMARY,n_boot=N_BOOT,seed=SEED,
             cascade_labels=list(CASCADE_LABELS),ensemble_specs=[list(x) for x in E19_SPECS],
             conditions="full, strict accel-only expert, strict gyro-only expert; "
                        "historical perturbation results indexed separately",
             bootstrap="2000 paired whole-subject resamples of nine official test subjects. "
                       "Same multiplicities shared across all 12 LOCO runs and all methods. "
                       "Condition on all twelve classes represented; percentile intervals "
                       "are descriptive, not confirmatory; no independent test claim.",
             temporal="E20 skipped: no verified chronological window/recording index in local HAPT.",
             selection="Shortlist fixed from previous exploratory results. No new test fitting, "
                       "selection or calibration. E12 geometry references reconstructed "
                       "by original helper on known Train data only. Historical catalog "
                       "is descriptive and may contain redundant configurations.")
    return reg,c


def metric(y,p,score,u):
    known=y!=u
    truth=np.where(known,y,0)
    labels=np.array([c for c in CLASSES if c!=u])
    return dict(known_acceptance=float(np.mean(p[known]!=0)),
                known_macro_acceptance=float(np.mean([np.mean(p[y==c]!=0) for c in labels])),
                unknown_recall=float(np.mean(p[~known]==0)),
                known_macro_f1=float(f1_score(truth,p,labels=labels,average="macro",zero_division=0)),
                open_macro_f1=float(f1_score(truth,p,labels=np.r_[0,labels],average="macro",zero_division=0)),
                auroc=float(roc_auc_score(~known,score)))


def select_row(table,u,target,keys):
    d=table[(table.unknown_class==u)&np.isclose(table.target,target)]
    for k,v in keys.items(): d=d[d[k]==v]
    assert len(d)==1,(u,target,keys,len(d))
    return d.iloc[0]


def label_encode(v):
    code=lambda x:"".join(c for c in str(x).lower() if c.isalnum())
    names={code(v):k for k,v in NAMES.items()}
    a=v.map(lambda x:names.get(code(x)))
    assert a.notna().all(),v[a.isna()].unique()
    return a.to_numpy(dtype=int)


def baseline(u,target,y,s,method):
    p=ROOT/"results"/BASE[method]/"predictions"/f"unknown_{u:02d}.csv"
    d=csv(p)
    d=d[np.isclose(d.target_known_acceptance.fillna(-1),target)].copy()
    if method=="C": d=d.rename(columns={"sample_index":"test_row_index"})
    d=d.sort_values("test_row_index")
    np.testing.assert_array_equal(d.test_row_index,np.arange(len(y)))
    np.testing.assert_array_equal(d.true_activity_id,y)
    np.testing.assert_array_equal(d.subject_id,s)
    assert (d.unknown_class_id==u).all()
    np.testing.assert_array_equal(label_encode(d.evaluation_label),np.where(y==u,0,y))
    pred=d.predicted_label_id.to_numpy(dtype=int) if method=="A" else label_encode(d.predicted_label)
    score=d.novelty_score.to_numpy(dtype=float)
    assert np.isfinite(score).all() and np.isfinite(d.rejection_threshold).all()
    np.testing.assert_array_equal(pred==0,score>d.rejection_threshold.to_numpy())
    return pred,score


def qpred(pred,o,t,target):
    threshold=float(np.quantile(o,target))
    return np.where(t>threshold,0,pred),t


def join_aligned(path,key,rows,y,s):
    a=csv(path)
    assert a[key].is_unique
    a=a.set_index(key).loc[rows]
    np.testing.assert_array_equal(a.true_activity_id,y)
    np.testing.assert_array_equal(a.subject_id,s)
    return a


def build_loco(u,x,y,s,xt,yt,st,masks,choices,tables):
    entries=[]
    def add(name,mode,target,pred,score,src,keys,category):
        pred=np.asarray(pred,dtype=int); score=np.asarray(score,dtype=float)
        assert pred.shape==score.shape==yt.shape
        assert np.isfinite(score).all() and set(np.unique(pred))<=({0}|set(CLASSES)-{u})
        m=metric(yt,pred,score,u)
        ref=select_row(tables[src],u,target,keys)
        parity={}
        for key in M:
            if key in ref.index and pd.notna(ref[key]):
                delta=abs(m[key]-float(ref[key]))
                assert delta<1e-8,(u,name,mode,target,key,delta)
                parity[key]=delta
        assert len(parity)>=5
        entries.append(dict(method=name,mode=mode,target=target,category=category,
                            source=str(src.relative_to(RES)),source_keys=keys,
                            pred=pred.astype(np.int8),score=score,metrics=m,parity=parity))
    # Original Parts A/B/C, original classifier and rejection decisions.
    for m in BASE:
        for target in TARGETS:
            p,t=baseline(u,target,yt,st,m)
            add("Part_"+m,"full",target,p,t,E0,{"method":m},"original")
    # Historical cascade family and selected development rules.
    op,tp,ro,rt,_=e12.e10.outer_scores(u,x,y,s,xt,yt,st)
    co,qt=e12.banks(ro,op,rt,tp,e12.e8_rank_factory())
    variants=e12.eval_choices(choices,u)
    for label in CASCADE_LABELS:
        rule=e12.SPECS[variants[label]]
        for target in TARGETS:
            _,r,_=e12.calibration_and_apply(rule,co,qt,target)
            p=np.where(r[0],0,tp)
            category=("development_selected" if label.startswith("selected_") else
                      "development_selected_within_family" if label in e12.FAMILIES else "exploratory_fixed")
            add("E12_"+label,"full",target,p,r[-1],E12,{"detector":label},category)
    # E14 strongest observed hybrid: SVM classifier + original kNN and LR entropy.
    name=f"unknown_{u:02d}"
    keep=np.flatnonzero(y!=u)
    b13=joblib.load(e13.OUT/(name+".joblib"))
    np.testing.assert_array_equal(b13["known_y"],y[keep])
    pair,geo,(op,os)=b13["models"]["svm"]
    tp,_=e13.score(pair,geo,xt)
    a=join_aligned(RES/"02_alternative_novelty_scores/model_cache"/f"{name}_oof.csv",
                   "row_index",keep,y[keep],s[keep])
    z=join_aligned(RES/"02_alternative_novelty_scores/model_cache"/f"{name}_test.csv",
                   "test_row_index",np.arange(len(yt)),yt,st)
    bo=join_aligned(ROOT/"results/pooled_knn_lr/oof"/f"{name}.csv",
                    "row_index",keep,y[keep],s[keep])
    bt=csv(ROOT/"results/pooled_knn_lr/predictions"/f"{name}.csv")
    bt=bt[np.isclose(bt.target_known_acceptance,.95)].sort_values("test_row_index")
    np.testing.assert_array_equal(bt.test_row_index,np.arange(len(yt)))
    np.testing.assert_array_equal(bt.true_activity_id,yt)
    np.testing.assert_array_equal(bt.subject_id,st)
    a1,t1=e15.conditional(bo.novelty_score.to_numpy(),bt.novelty_score.to_numpy(),op,tp)
    a2,t2=e15.conditional(a.entropy.to_numpy(),z.entropy.to_numpy(),op,tp)
    for target in TARGETS:
        p,t=qpred(tp,np.maximum(a1,a2),np.maximum(t1,t2),target)
        add("E14_SVM_knn_entropy_max","full",target,p,t,E14,
            {"classifier":"svm","detector":"knn+lr_entropy","calibration":"max"},"exploratory_fixed")
    del b13
    # E15 and E17 share identical frozen classifiers and feature masks.
    old=joblib.load(e15.OUT/"model_cache"/(name+".joblib"))
    e15.verify_bank_checkpoint(old,u,jload(e15.OUT/"freeze.json")["registration_sha256"],y,s)
    proto=joblib.load(e17.OUT/"model_cache"/(name+".joblib"))
    e17.verify_checkpoint(proto,u,jload(e17.OUT/"freeze.json")["registration_sha256"],y,s)
    for mode in MODES:
        bundle=old["bundles"][mode]
        q=e15.available_query(bundle,xt,mode,mode,masks)
        raw=e15.score_bundle(bundle,q)
        scenario=e17.SCENARIOS[mode]
        families=[("svm","max_confidence_pca"),("lr","max_confidence_pca")]
        if mode=="gyro": families.extend([("svm","conditional_confidence"),("mlp","global_confidence")])
        for fam,det in families:
            ob=old["banks"][e17.BANKS[mode]][fam]
            tb=raw[fam]
            available={k:(a,b) for k,a,b in e15.detector_scores(ob,tb,fam)}
            o,t=available[det]
            for target in TARGETS:
                p,v=qpred(tb["pred"],o,t,target)
                add(f"E15_{fam}_{det}",mode,target,p,v,E15,
                    {"scenario":scenario,"classifier":fam,"detector":det},"exploratory_fixed")
        ob=old["banks"][e17.BANKS[mode]]["svm"]; tb=raw["svm"]
        ca,ct=e15.conditional(ob["scores"]["confidence"],tb["scores"]["confidence"],ob["pred"],tb["pred"])
        w=e17.project(bundle,q)
        for det in ("proto_04_raw","proto_04_radius"):
            o=proto["oof"][mode][det]
            t=e17.score_one(proto["references"][mode],w,det)
            a,b=e15.conditional(o,t,ob["pred"],tb["pred"])
            p,v=qpred(tb["pred"],np.maximum(ca,a),np.maximum(ct,b),PRIMARY)
            add("E17_SVM_"+det+"_max",mode,PRIMARY,p,v,E17,
                {"mode":mode,"classifier":"svm","detector":det,"calibration":"confidence_max"},"exploratory_fixed")
    del old,proto
    # Frozen E18 and E19 matched/calibrated ensembles.
    old=joblib.load(e18.OUT/"model_cache"/(name+".joblib"))
    new=joblib.load(e19.OUT/"model_cache"/(name+".joblib"))
    e18.verify(old,u,jload(e18.OUT/"freeze.json")["registration_sha256"],y,s)
    e19.verify(new,u,jload(e19.OUT/"freeze.json")["registration_sha256"],y,s,old)
    for mode in MODES:
        a=old["modes"][mode]; b=new["modes"][mode]; xx=xt[:,masks[mode]]
        q=e18.features(e18.raw_score(a["base"],xx,np.arange(len(yt))),a["reference"])
        for det in ("max_entropy_proto4","max_entropy_knn9","selected"):
            actual=a["selected"] if det=="selected" else det
            score=e18.detector(q,actual,a["models"].get(actual))
            for target in TARGETS:
                p,v=qpred(q["pred"],a["calibration"][actual],score,target)
                add("E18_"+det,mode,target,p,v,E18,{"mode":mode,"detector":det},
                    "development_selected" if det=="selected" else "exploratory_fixed")
        queries=[e18.features(e18.raw_score(m["base"],xx,np.arange(len(yt))),m["reference"]) for m in b["members"]]
        pred=e19.vote(np.stack([q["pred"] for q in queries]))
        for det,policy in E19_SPECS:
            ps=np.stack([e19.tail_p(m["cal"][det],e18.detector(q,det,m["models"].get(det)))
                         for q,m in zip(queries,b["members"])])
            pv=(np.minimum(1.,3*ps.min(0)) if policy=="ensemble_bonferroni"
                else np.minimum(1.,1.5*np.median(ps,axis=0)))
            for target in TARGETS:
                p=np.where(pv<=round(1-target,12),0,pred)
                add(f"E19_{det}_{policy}",mode,target,p,1-pv,E19,
                    {"mode":mode,"detector":det,"policy":policy},"exploratory_fixed")
    keys=[(a["method"],a["mode"],a["target"]) for a in entries]
    assert len(keys)==len(set(keys))
    return entries


def reconstruct(raw,x,y,s,xt,yt,st,masks,reg,choices,only):
    OUT.mkdir(parents=True,exist_ok=True)
    r=OUT/"registration.json"
    if r.exists(): assert jload(r)==reg,"Registration drift, preserve old output"
    else:
        assert not any(OUT.iterdir()),"Unregistered output"
        writej(r,reg)
    rg=sha(r)
    cache=OUT/"prediction_checkpoints"; cache.mkdir(exist_ok=True)
    tables={p:csv(p) for p in (E0,E12,E14,E15,E17,E18,E19)}
    for u in only:
        dest=cache/f"unknown_{u:02d}.joblib"
        if dest.exists():
            verify_checkpoint(joblib.load(dest),u,rg,yt,st)
            print(f"LOCO {u:02d}: verified checkpoint reused",flush=True)
            continue
        t=time.perf_counter()
        entries=build_loco(u,x,y,s,xt,yt,st,masks,choices,tables)
        b=dict(u=u,registration_sha256=rg,y=yt,subjects=st,entries=entries)
        verify_checkpoint(b,u,rg,yt,st)
        tmp=dest.with_suffix(".joblib.tmp"); joblib.dump(b,tmp,compress=3); tmp.replace(dest)
        print(f"LOCO {u:02d}: {len(entries)} operating points, historical parity PASS; "
              f"{time.perf_counter()-t:.1f}s",flush=True)
    paths=[cache/f"unknown_{u:02d}.joblib" for u in CLASSES]
    print(f"Prediction checkpoints: {sum(p.exists() for p in paths)}/12")
    if not all(p.exists() for p in paths):
        print("E21 RECONSTRUCTION CHECKPOINT: COMPLETE"); return
    f=OUT/"prediction_freeze.json"
    receipt=dict(registration_sha256=rg,checkpoints={p.name:sha(p) for p in paths})
    if f.exists(): assert jload(f)==receipt
    else: writej(f,receipt)
    print("E21 PREDICTION FREEZE: PASS")


def verify_checkpoint(b,u,rg,yt,st):
    assert b["u"]==u and b["registration_sha256"]==rg
    np.testing.assert_array_equal(b["y"],yt)
    np.testing.assert_array_equal(b["subjects"],st)
    assert b["entries"]
    keys=[(a["method"],a["mode"],a["target"]) for a in b["entries"]]
    assert len(keys)==len(set(keys))
    for a in b["entries"]:
        assert len(a["pred"])==len(a["score"])==len(yt)
        assert max(a["parity"].values())<1e-8
        assert set(a["metrics"])==set(M)


def confusion(y,p,subjects,u):
    truth=np.where(y==u,0,y)
    out=[]
    for s in np.unique(subjects):
        i=subjects==s
        out.append(np.bincount(13*truth[i]+p[i],minlength=169).reshape(13,13))
    return np.stack(out)


def from_confusion(C):
    """C: [..., 12 LOCO, 13 true, 13 predicted], or one LOCO with own helper."""
    C=np.asarray(C,float)
    assert C.shape[-3:]==(12,13,13)
    gt=C.sum(-1); predicted=C.sum(-2); tp=np.diagonal(C,axis1=-2,axis2=-1)
    known=np.ones((12,13),bool); known[:,0]=False
    known[np.arange(12),np.arange(1,13)]=False
    active=known.copy(); active[:,0]=True
    # All classes supported under bootstrap filtering. Explicit mask excludes u.
    assert np.all(gt[...,active]>0)
    ka=1-(C[...,1:,0].sum(-1)/gt[...,1:].sum(-1))
    cand=np.divide(gt-C[...,0],gt,out=np.zeros_like(gt),where=gt>0)
    mka=(cand*known).sum(-1)/11
    ur=tp[...,0]/gt[...,0]
    f1=np.divide(2*tp,gt+predicted,out=np.zeros_like(tp),where=(gt+predicted)>0)
    kf=(f1*known).sum(-1)/11
    of=(f1*active).sum(-1)/12
    return np.stack([ka,mka,ur,kf,of],axis=-1).mean(-2)


def draws_for_subjects(yt,st,n=N_BOOT):
    ids=np.unique(st); support=np.stack([np.bincount(yt[st==s],minlength=13)[1:] for s in ids])
    rng=np.random.default_rng(SEED)
    kept=[]; rejected=0; generated=0
    while len(kept)<n:
        w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)))
        generated+=1
        if ((w@support)>0).all(): kept.append(w)
        else: rejected+=1
    return ids,np.stack(kept),dict(requested=n,generated=generated,rejected_missing_activity=rejected,
                                 seed=SEED,subjects=ids.tolist())


def aggregate_boot(C,weights,chunk=128):
    # C is (subject, LOCO, true label, predicted label) after transposition.
    arr=np.transpose(C,(1,0,2,3))
    out=[]
    for i in range(0,len(weights),chunk):
        draws=np.tensordot(weights[i:i+chunk],arr,axes=(1,0))
        out.append(from_confusion(draws))
    return np.concatenate(out,axis=0)


def status_for(exp,det):
    if exp=="E0": return "original"
    if exp=="E12" and det in e12.FAMILIES: return "development_selected_within_family"
    if (exp in ("E10","E12","E18","E19") and
            ("selected" in det or (exp=="E10" and det.startswith("e10_")))):
        # E19 uses E18-selected detector with new fixed policy, not an E19
        # development-selected ensemble; avoid overstating this distinction.
        return "e18_selected_detector_historical_or_new_policy" if exp=="E19" else "development_selected"
    return "exploratory_fixed"


def catalog(core):
    """Return the historical observed catalog, one config/target row per stage."""
    rows=[]
    b=core[core.category=="original"]
    for r in b.itertuples():
        rows.append(dict(experiment="E0",configuration=r.method,mode="full",
                         target=r.target,source=str(E0.relative_to(RES)),
                         category="original",deployable=True,**{k:getattr(r,k) for k in M}))
    for exp,rel,fields,filt in CATALOG:
        d=csv(RES/rel)
        if filt: d=d[d[filt[0]]==filt[1]]
        if exp=="E16": d=d[d.condition.isin(["clean","accelerometer_mask","gyroscope_mask"])]
        cols=[k for k in M if k in d.columns]
        assert {"known_acceptance","unknown_recall","open_macro_f1"}<=set(cols),(rel,cols)
        for key,g in d.groupby(list(fields)+["target"],dropna=False):
            assert len(g)==12 and set(g.unknown_class)==set(CLASSES),(rel,key,len(g))
            vals=dict(zip(fields,key[:-1])); t=float(key[-1])
            cfg=" | ".join(str(v) for v in key[:-1])
            mode="full"; deployable=True
            if exp=="E15":
                scen=vals["scenario"]
                mode="full" if scen=="clean_full" else "accel" if scen.startswith("accel_only_") else "gyro" if scen.startswith("gyro_only_") else None
                assert mode is not None,scen
            elif exp=="E16": mode={"clean":"full","accelerometer_mask":"gyro","gyroscope_mask":"accel"}[vals["condition"]]
            elif exp in ("E17","E18","E19"): mode=vals["mode"]
            # Non-deployed averages of alternative fitted split models are not
            # a single prediction policy; do not include in deployable Pareto.
            if exp=="E19" and vals["policy"] in ("split_pooled","split_matched"): deployable=False
            row=dict(experiment=exp,configuration=cfg,mode=mode,target=t,source=rel,
                     category=status_for(exp,str(vals.get("detector",cfg))),deployable=deployable)
            row.update({k:float(g[k].mean()) if k in cols else np.nan for k in M})
            rows.append(row)
    d=pd.DataFrame(rows)
    d["eligibility"]=np.where(d.known_macro_acceptance.isna(),"macro acceptance unavailable",
          np.where((d.known_acceptance>=.95)&(d.known_macro_acceptance>=.90),"eligible","ineligible"))
    return d


def pareto(d):
    metrics=["known_acceptance","known_macro_acceptance","unknown_recall","open_macro_f1"]
    r=[]
    for mode,g in d[d.deployable & d[metrics].notna().all(axis=1)].groupby("mode"):
        v=g[metrics].to_numpy()
        # O(n^2), but small with < thousands of registered candidates.
        keep=np.ones(len(v),bool)
        for i in range(len(v)):
            dom=(v>=v[i]-1e-12).all(axis=1)&(v>v[i]+1e-12).any(axis=1)
            keep[i]=not dom.any()
        r.append(g.iloc[np.flatnonzero(keep)])
    return pd.concat(r,ignore_index=True)


def coverage():
    rows=[]
    for exp,rel,n in COVERAGE:
        d=csv(RES/rel)
        assert len(d)==n,(exp,rel,len(d),n)
        if exp=="E7": assert d.passed.astype(str).str.lower().eq("true").all()
        rows.append(dict(experiment=exp,source=rel,expected_rows=n,actual_rows=len(d),status="PASS"))
    rows.append(dict(experiment="E20",source="local HAPT sequence preflight",
        expected_rows=0,actual_rows=0,status="SKIPPED: unverified chronological order and recording boundaries"))
    return pd.DataFrame(rows)


def evidence_index():
    entries=[]
    dest=OUT/"historical_evidence"
    dest.mkdir(exist_ok=True)
    for label,rel in EVIDENCE:
        p=RES/rel
        if not p.exists():
            entries.append(dict(label=label,source=rel,status="MISSING",rows=0,sha256="")); continue
        d=csv(p)
        # Copy only explicit tables; preserve original column names, conditions,
        # seed/mask semantics and timing scope, not cross-normalized.
        write(dest/(label+".csv"),d)
        entries.append(dict(label=label,source=rel,status="PRESENT",rows=len(d),sha256=sha(p)))
    # Additional measured timing table discovered by exact schema in E12.
    for p in sorted(e12.OUT.glob("*timing*summary*.csv")):
        if str(p.relative_to(RES)) in {x[1] for x in EVIDENCE}: continue
        d=csv(p); label="cascade_"+p.stem
        write(dest/(label+".csv"),d)
        entries.append(dict(label=label,source=str(p.relative_to(RES)),status="PRESENT",rows=len(d),sha256=sha(p)))
    return pd.DataFrame(entries)


def make_figures(core,loco,cat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    target=OUT/"figures"; target.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for ax,mode in zip(axes,MODES):
        d=cat[(cat["mode"]==mode)&cat.deployable&cat.known_macro_acceptance.notna()]
        points=ax.scatter(100*d.known_acceptance,100*d.unknown_recall,c=d.open_macro_f1,
                   s=13,cmap="viridis",vmin=0.5,vmax=0.8,alpha=.65)
        coremode=core[(core["mode"]==mode)&np.isclose(core.target,.95)]
        ax.scatter(100*coremode.known_acceptance,100*coremode.unknown_recall,
                   facecolors="none",edgecolors="#333333",s=50,linewidths=.8,label="Reconstructed 95% points")
        ax.axvline(95,color="grey",ls="--",lw=.8)
        ax.set_title({"full":"Both sensors","accel":"Accelerometer only","gyro":"Gyroscope only"}[mode])
        ax.set_xlabel("Known acceptance (%)"); ax.set_ylabel("Unknown recall (%)")
        ax.grid(alpha=.15)
    fig.colorbar(points,ax=axes,label="Open-set macro-F1",extend="both",shrink=.85)
    fig.suptitle("Historical open-set trade-offs (all registered targets; exploratory)")
    for ext in ("png","svg"): fig.savefig(target/f"historical_tradeoffs.{ext}",dpi=220)
    plt.close(fig)
    methods=["Part_A","Part_B","Part_C","E12_S2_knn_entropy","E14_SVM_knn_entropy_max",
             "E17_SVM_proto_04_radius_max","E18_max_entropy_proto4"]
    d=loco[(loco["mode"]=="full")&np.isclose(loco.target,.95)&loco.method.isin(methods)]
    arr=d.pivot(index="method",columns="unknown_class",values="unknown_recall").reindex(methods)
    fig,ax=plt.subplots(figsize=(13,4.8),constrained_layout=True)
    img=ax.imshow(arr.to_numpy()*100,aspect="auto",vmin=0,vmax=100,cmap="viridis")
    ax.set_yticks(range(len(arr)),labels=arr.index)
    ax.set_xticks(range(12),labels=[NAMES[c] for c in CLASSES],rotation=40,ha="right")
    ax.set_title("Unknown recall by withheld activity, 95% calibration target")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val=100*arr.iloc[i,j]
            ax.text(j,i,f"{val:.0f}",ha="center",va="center",fontsize=8,
                    color="white" if val<65 else "black")
    fig.colorbar(img,ax=ax,label="Recall (%)")
    for ext in ("png","svg"): fig.savefig(target/f"activity_recall.{ext}",dpi=220)
    plt.close(fig)


def summarize(reg,yt,st):
    r=OUT/"registration.json"; assert jload(r)==reg
    rg=sha(r)
    f=jload(OUT/"prediction_freeze.json"); assert f["registration_sha256"]==rg
    assert not (OUT/"complete.json").exists(),"E21 already completed; preserve results"
    ck=OUT/"prediction_checkpoints"
    assert set(f["checkpoints"])=={f"unknown_{u:02d}.joblib" for u in CLASSES}
    bank={}; rows=[]; parity=[]; subject_rows=[]; activity_rows=[]
    for u in CLASSES:
        name=f"unknown_{u:02d}.joblib"
        assert sha(ck/name)==f["checkpoints"][name]
        b=joblib.load(ck/name); verify_checkpoint(b,u,rg,yt,st)
        for a in b["entries"]:
            k=(a["mode"],a["method"],a["target"])
            p=a["pred"]; C=confusion(yt,p,st,u)
            assert C.sum()==len(yt)
            bank.setdefault(k,{})[u]=C
            row=dict(unknown_class=u,mode=k[0],method=k[1],target=k[2],
                     category=a["category"],source=a["source"],**a["metrics"])
            rows.append(row)
            for m,v in a["parity"].items():
                parity.append(dict(unknown_class=u,mode=k[0],method=k[1],target=k[2],
                                   metric=m,absolute_difference=v))
            for sid,c in zip(np.unique(st),C):
                for i,j in zip(*np.nonzero(c)):
                    subject_rows.append(dict(unknown_class=u,mode=k[0],method=k[1],target=k[2],
                                subject_id=int(sid),true_open_class=int(i),predicted_class=int(j),count=int(c[i,j])))
            for c in CLASSES:
                ix=yt==c
                activity_rows.append(dict(unknown_class=u,mode=k[0],method=k[1],target=k[2],
                   true_class=c,activity=NAMES[c],support=int(ix.sum()),
                   rejection_rate=float((p[ix]==0).mean()),
                   accepted_correct_rate=float((p[ix]==c).mean()) if c!=u else np.nan))
    loco=pd.DataFrame(rows)
    assert not loco.duplicated(["unknown_class","mode","method","target"]).any()
    assert all(set(v)==set(CLASSES) for v in bank.values())
    assert len(loco)==len(bank)*12
    core=loco.groupby(["mode","method","target","category","source"],as_index=False)[list(M)].mean()
    core["eligible"]=(core.known_acceptance>=.95)&(core.known_macro_acceptance>=.90)
    write(OUT/"core_loco_metrics.csv",loco); write(OUT/"core_summary.csv",core)
    write(OUT/"historical_metric_parity.csv",pd.DataFrame(parity))
    write(OUT/"per_activity_metrics.csv",pd.DataFrame(activity_rows))
    sc=pd.DataFrame(subject_rows); write(OUT/"subject_confusion_counts.csv",sc)
    # Derive per-subject known retention and unknown recall; no imputation for
    # subjects lacking a withheld class. Subject-level F1 not forced on absent labels.
    v=sc.copy()
    v["unknown_support"]=np.where(v.true_open_class==0,v["count"],0)
    v["unknown_detected"]=np.where((v.true_open_class==0)&(v.predicted_class==0),v["count"],0)
    v["known_support"]=np.where(v.true_open_class!=0,v["count"],0)
    v["known_accepted"]=np.where((v.true_open_class!=0)&(v.predicted_class!=0),v["count"],0)
    sg=v.groupby(["mode","method","target","unknown_class","subject_id"],as_index=False)[
        ["unknown_support","unknown_detected","known_support","known_accepted"]].sum()
    sg["known_acceptance"]=sg.known_accepted/sg.known_support.replace(0,np.nan)
    sg["unknown_recall"]=sg.unknown_detected/sg.unknown_support.replace(0,np.nan)
    write(OUT/"subject_loco_rates.csv",sg)
    # Cluster bootstrap shares subject multiplicities across activities and methods.
    ids,weights,meta=draws_for_subjects(yt,st)
    writej(OUT/"bootstrap_config.json",meta)
    write(OUT/"bootstrap_subject_multiplicities.csv",pd.DataFrame(weights,columns=[f"subject_{s}" for s in ids]))
    intervals=[]; point_arrays={}; boots={}; sensitivity=[]
    for k,v in bank.items():
        # Exact point parity on counts for all reconstructed operating points.
        C=np.stack([v[u] for u in CLASSES])
        point=from_confusion(C.sum(1))
        r=core[(core["mode"]==k[0])&(core.method==k[1])&np.isclose(core.target,k[2])].iloc[0]
        np.testing.assert_allclose(point,r[list(BM)].to_numpy(dtype=float),atol=1e-12,rtol=1e-12)
        # All primary operating points, plus E19's registered 90% ensemble
        # operating points. Not a new threshold search.
        if not (np.isclose(k[2],PRIMARY) or (k[1].startswith("E19_") and np.isclose(k[2],.90))):
            continue
        t=aggregate_boot(C,weights)
        point_arrays[k]=point; boots[k]=t
        for j,m in enumerate(BM):
            lo,hi=np.quantile(t[:,j],[.025,.975])
            intervals.append(dict(mode=k[0],method=k[1],target=k[2],metric=m,
                                  estimate=point[j],lower_95=lo,upper_95=hi))
        # Leave one whole subject out, same fixed labels and no refit.
        for i,sid in enumerate(ids):
            cc=C.sum(1)-C[:,i]
            if np.any(cc[:,0,:].sum(1)==0): continue
            active=np.ones((12,13),bool); active[np.arange(12),np.arange(1,13)]=False
            if np.any(cc.sum(-1)[active]==0): continue
            vv=from_confusion(cc)
            for j,m in enumerate(BM):
                sensitivity.append(dict(mode=k[0],method=k[1],target=k[2],
                                        omitted_subject=int(sid),metric=m,value=vv[j]))
    paired=[]
    refs={"full":("full","Part_A",.95),
          "accel":("accel","E15_svm_max_confidence_pca",.95),
          "gyro":("gyro","E15_svm_conditional_confidence",.95)}
    extra_refs={"full": [("full","E14_SVM_knn_entropy_max",.95)]}
    for k,t in boots.items():
        for ref in [refs[k[0]]]+extra_refs.get(k[0],[]):
            if k==ref: continue
            d=t-boots[ref]; point=point_arrays[k]-point_arrays[ref]
            for j,m in enumerate(BM):
                lo,hi=np.quantile(d[:,j],[.025,.975])
                paired.append(dict(mode=k[0],method=k[1],target=k[2],
                       reference=ref[1],reference_target=ref[2],metric=m,delta=point[j],
                       lower_95=lo,upper_95=hi))
    write(OUT/"subject_bootstrap_intervals.csv",pd.DataFrame(intervals))
    write(OUT/"paired_subject_bootstrap.csv",pd.DataFrame(paired))
    write(OUT/"leave_one_subject_out_sensitivity.csv",pd.DataFrame(sensitivity))
    cat=catalog(core); write(OUT/"historical_catalog.csv",cat)
    write(OUT/"historical_pareto.csv",pareto(cat))
    audit=coverage(); write(OUT/"completeness_audit.csv",audit)
    idx=evidence_index(); write(OUT/"historical_evidence_index.csv",idx)
    make_figures(core,loco,cat)
    print("\nHISTORICAL PARITY: PASS; max absolute difference",pd.DataFrame(parity).absolute_difference.max())
    print("CONFUSION-COUNT METRIC PARITY: PASS")
    print("COVERAGE:",len(audit)-1,"historical tables passed; E20 skipped")
    cols=["method","target","known_acceptance","known_macro_acceptance","unknown_recall","open_macro_f1","auroc"]
    for mode in MODES:
        d=core[core["mode"]==mode]
        print("\n"+mode.upper()+" CORE: best F1 at 95%")
        print(d[np.isclose(d.target,.95)].sort_values("open_macro_f1",ascending=False)[cols].head(12).round(4).to_string(index=False))
        print("\n"+mode.upper()+" CORE: highest eligible recall at any registered target")
        print(d[d.eligible].sort_values("unknown_recall",ascending=False)[cols].head(12).round(4).to_string(index=False))
        z=cat[(cat["mode"]==mode)&cat.deployable]
        fields=["experiment","configuration","target","known_acceptance","known_macro_acceptance","unknown_recall","open_macro_f1"]
        print("\n"+mode.upper()+" ALL HISTORICAL: highest eligible recall")
        print(z[z.eligibility=="eligible"].sort_values("unknown_recall",ascending=False)[fields].head(8).round(4).to_string(index=False))
        print("\n"+mode.upper()+" ALL HISTORICAL: highest F1 at 95%")
        print(z[np.isclose(z.target,.95)].sort_values("open_macro_f1",ascending=False)[fields].head(8).round(4).to_string(index=False))
    # Compact important paired comparisons, with explicit target.
    delta=pd.DataFrame(paired)
    shortlist=["E12_S2_knn_entropy","E14_SVM_knn_entropy_max","E17_SVM_proto_04_radius_max",
               "E18_max_entropy_proto4","E19_max_entropy_proto4_ensemble_adjusted_median",
               "E19_knn_raw_ensemble_bonferroni"]
    print("\nPAIRED SUBJECT BOOTSTRAP (exploratory; delta vs named same-mode reference)")
    z=delta[delta.method.isin(shortlist)&delta.metric.isin(["unknown_recall","open_macro_f1"])]
    print(z.round(4).to_string(index=False))
    print("\nEVIDENCE INDEX")
    print(idx[["label","status","rows"]].to_string(index=False))
    print(f"Core operating points: {len(core)}; LOCO records: {len(loco)}; "
          f"historical catalog rows: {len(cat)}; subject bootstrap draws: {N_BOOT}")
    paths=[p for p in OUT.rglob("*") if p.is_file() and "prediction_checkpoints" not in p.parts]
    writej(OUT/"complete.json",dict(registration_sha256=rg,prediction_freeze_sha256=sha(OUT/"prediction_freeze.json"),
            hashes={str(p.relative_to(OUT)):sha(p) for p in sorted(paths)},
            core_operating_points=len(core),loco_records=len(loco),historical_catalog_rows=len(cat),
            status="COMPLETE; no extension result was overwritten"))
    print("E21 FINAL COMPARATIVE EVALUATION: COMPLETE")


def self_test():
    # All 12 classes occur for each synthetic subject; verify confusion parity
    # and paired bootstrap invariance. Does not use official Train or Test.
    rng=np.random.default_rng(3)
    s=np.repeat(np.arange(9),12*3)
    y=np.tile(np.repeat(np.arange(1,13),3),9)
    counts=[]; points=[]
    for u in CLASSES:
        allowed=np.array([0]+[c for c in CLASSES if c!=u])
        p=rng.choice(allowed,len(y)); score=rng.random(len(y))
        points.append([metric(y,p,score,u)[k] for k in BM])
        counts.append(confusion(y,p,s,u))
    C=np.stack(counts)
    np.testing.assert_allclose(from_confusion(C.sum(1)),np.mean(points,axis=0),atol=1e-12)
    ids,w,meta=draws_for_subjects(y,s,n=20)
    a=aggregate_boot(C,w)
    assert a.shape==(20,len(BM))
    np.testing.assert_array_equal(a,aggregate_boot(C,w))
    for i in range(20):
        indices=np.concatenate([np.tile(np.flatnonzero(s==j),w[i,j]) for j in ids])
        assert len(indices)>0
        np.testing.assert_allclose(a[i],from_confusion(np.tensordot(w[i],C,axes=(0,1))))
    print("E21 SYNTHETIC BOOTSTRAP AND CONFUSION-METRIC PARITY: PASS")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--phase",choices=["reconstruct","summarize","self-test"],required=True)
    ap.add_argument("--only",nargs="+",type=int,default=list(CLASSES))
    a=ap.parse_args()
    if a.phase=="self-test": self_test();return
    assert len(a.only)==len(set(a.only)) and set(a.only)<=set(CLASSES)
    raw=e15.raw_root()
    _,masks=e15.corrected_mapping(csv(e15.MAPPING))
    reg,choices=registrations(raw)
    x,y,s=e15.load_split(raw,"train")
    xt,yt,st=e15.load_split(raw,"test")
    assert not np.intersect1d(s,st).size
    if a.phase=="reconstruct": reconstruct(raw,x,y,s,xt,yt,st,masks,reg,choices,a.only)
    else:
        assert set(a.only)==set(CLASSES)
        summarize(reg,yt,st)

if __name__=="__main__": main()
