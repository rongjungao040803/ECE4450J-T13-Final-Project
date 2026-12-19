#!/usr/bin/env python3
"""Harmonize E10 metrics and run a final frozen-score robustness comparison.

Run from the project root, next to the original e10_optimized_fusion.py.
Existing experiment files and frozen E10 selections are never modified.
"""
import argparse
import ast
import hashlib
import json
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
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import e10_optimized_fusion as e10

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
RESULTS = EXT / "results"
E0 = RESULTS / "00_baseline_verification"
E6 = RESULTS / "06_sensor_robustness"
E8 = RESULTS / "08_knn_calibration"
E10 = RESULTS / "10_optimized_fusion"
E11 = RESULTS / "11_final_robustness"
TARGET = .95
ANCHORS = ["msp_raw", "entropy_raw", "entropy_conditional", "knn_raw",
           "knn_conditional", "pca_128_raw", "pca_256_raw", "ridge_add_0.50_raw"]
HISTORIC = {"entropy_regularized": "e3_entropy_regularized",
            "entropy_mahalanobis_ocsvm_max": "e4_three_detector_max",
            "mahalanobis": "original_mahalanobis_A_gate",
            "ocsvm": "ocsvm_A_gate"}
METRICS = ["known_acceptance", "known_macro_acceptance", "unknown_recall",
           "known_macro_f1", "known_only_macro_f1", "open_macro_f1", "auroc"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(frame, path):
    if path.exists():
        raise FileExistsError(f"Will not overwrite {path}")
    frame.to_csv(path, index=False)


def assert_close(a, b, label, atol=1e-9):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol, err_msg=label)


def verify_freeze():
    freeze = json.loads((E10 / "selection_freeze.json").read_text())
    for p, key in [("selected_rules.csv", "rules_sha256"),
                   ("candidate_specs.json", "specs_sha256"),
                   ("run_config.json", "config_sha256"),
                   ("proxy_metrics.csv", "proxy_metrics_sha256")]:
        assert digest(E10 / p) == freeze[key], f"Frozen E10 artifact modified: {p}"
    cfg = json.loads((E10 / "run_config.json").read_text())
    assert digest(Path(e10.__file__)) == cfg["script_sha256"], "Original E10 source changed"
    assert cfg["notebook_sha256"] == e10.sha(e10.git_file(e10.NOTEBOOK))
    assert cfg["settings_sha256"] == e10.sha(e10.git_file(e10.SETTINGS_FILE))
    raw = e10.raw_root()
    for name, h in cfg["train_sha256"].items():
        assert digest(raw / "Train" / name) == h
    return freeze


def harmonize_f1(frame, known_support, unknown_support, n_known):
    """Recover all-sample known-label F1 from the open F1 identity.

    Macro F1 over n_known+1 labels includes F1(unknown) as one term.
    Since true positives and false positives for unknown are recoverable
    from recall and acceptance, the full known-label macro F1 is exact.
    """
    out = frame.copy()
    ks, us = np.asarray(known_support, dtype=float), np.asarray(unknown_support, dtype=float)
    tp0 = us * out.unknown_recall.to_numpy()
    fp0 = ks * (1 - out.known_acceptance.to_numpy())
    tp, fp = np.rint(tp0), np.rint(fp0)
    assert_close(tp, tp0, "unknown TP integral", 1e-6)
    assert_close(fp, fp0, "unknown FP integral", 1e-6)
    fn = us - tp
    assert np.all((tp >= 0) & (tp <= us) & (fp >= 0) & (fp <= ks))
    f_unknown = 2 * tp / (2 * tp + fp + fn)
    out["known_only_macro_f1"] = out["known_macro_f1"]
    out["known_macro_f1"] = ((n_known + 1) * out.open_macro_f1 - f_unknown) / n_known
    out["unknown_f1"] = f_unknown
    assert out.known_macro_f1.between(0, 1).all()
    assert_close((n_known * out.known_macro_f1 + out.unknown_f1) / (n_known + 1),
                 out.open_macro_f1, "macro F1 identity")
    return out


def harmonize():
    verify_freeze()
    outputs = ["test_loco_metrics_harmonized.csv", "test_summary_harmonized.csv",
               "proxy_metrics_harmonized.csv", "proxy_summary_harmonized.csv",
               "selected_rules_harmonized.csv", "metric_harmonization_audit.csv"]
    if any((E10 / p).exists() for p in outputs):
        raise FileExistsError("Harmonized E10 files already exist. Preserve them.")
    base = pd.read_csv(E0 / "recomputed_loco_metrics.csv")
    original = base[base.method == "A"].copy()
    support = original[["unknown_class", "known_support", "unknown_support"]].drop_duplicates()
    assert len(support) == 12
    support = support.set_index("unknown_class")
    test = pd.read_csv(E10 / "test_loco_metrics.csv")
    assert len(test) == 360
    assert not test.duplicated(["unknown_class", "target", "detector"]).any()
    htest = harmonize_f1(test, test.unknown_class.map(support.known_support),
                        test.unknown_class.map(support.unknown_support), 11)
    parity = htest[htest.detector == "msp_raw"].merge(
        original, on=["unknown_class", "target"], suffixes=("_e10", "_e0"),
        validate="one_to_one")
    assert len(parity) == 36
    audits = []
    for metric in ["known_acceptance", "unknown_recall", "known_macro_f1", "open_macro_f1", "auroc"]:
        diff = np.abs(parity[metric+"_e10"]-parity[metric+"_e0"])
        assert_close(diff, 0, "E0/E10 MSP " + metric)
        audits.append(dict(check="E0_MSP_parity", metric=metric, max_absolute_difference=diff.max()))
    # The E10 original known_macro_f1 column was the known-only definition.
    e3 = pd.read_csv(RESULTS / "03_class_conditional_calibration/all_loco_metrics.csv")
    ref = e3[(e3.score == "msp") & (e3.calibration == "global")]
    p = htest[htest.detector == "msp_raw"].merge(ref, on=["unknown_class","target"],
                                               suffixes=("_e10","_e3"),validate="one_to_one")
    diff = np.abs(p.known_only_macro_f1_e10-p.known_only_macro_f1_e3)
    assert len(p) == 36
    assert_close(diff, 0, "E3/E10 known-only MSP parity")
    audits.append(dict(check="E3_MSP_known_only_parity", metric="known_only_macro_f1",
                       max_absolute_difference=diff.max()))
    train_y = np.loadtxt(e10.raw_root() / "Train/y_train.txt", dtype=int, ndmin=1)
    assert len(train_y) == 7767
    counts = pd.Series(train_y).value_counts()
    proxy = pd.read_csv(E10 / "proxy_metrics.csv")
    assert len(proxy) == 3072
    assert not proxy.duplicated(["outer_unknown","proxy_unknown","candidate"]).any()
    ks = len(train_y) - proxy.outer_unknown.map(counts) - proxy.proxy_unknown.map(counts)
    us = proxy.proxy_unknown.map(counts)
    hproxy = harmonize_f1(proxy, ks, us, 10)
    fields = METRICS + ["unknown_f1"]
    hsummary = hproxy.groupby(["outer_unknown","candidate"],as_index=False)[fields].mean()
    frozen = pd.read_csv(E10 / "selected_rules.csv")
    # F1 used for selection was open-set F1 (unchanged). Prove rules unchanged.
    _, check = e10.select_rules(hproxy)
    ordered = ["outer_unknown","objective","candidate","selection_status"]
    pd.testing.assert_frame_equal(
        frozen[ordered].reset_index(drop=True), check[ordered].reset_index(drop=True))
    hchosen = frozen[ordered].merge(hsummary, on=["outer_unknown","candidate"],
                                    validate="many_to_one")
    assert len(hchosen) == 24
    write_new(htest, E10 / outputs[0])
    summary = htest.groupby(["detector","target"],as_index=False)[fields].mean()
    write_new(summary, E10 / outputs[1])
    write_new(hproxy, E10 / outputs[2])
    write_new(hsummary, E10 / outputs[3])
    write_new(hchosen, E10 / outputs[4])
    write_new(pd.DataFrame(audits), E10 / outputs[5])
    print("E10 METRIC HARMONIZATION: PASS")
    print("E0 baseline parity: PASS (36 LOCO/target rows)")
    print("E3 known-only parity: PASS")
    print("Frozen E10 choices unchanged: PASS")
    print(summary[np.isclose(summary.target,TARGET)].sort_values("open_macro_f1",ascending=False).round(4).to_string(index=False))


def conditions_and_masks():
    cfg = json.loads((EXT / "configs/e06_feature_robustness.json").read_text())
    f = pd.read_csv(E6 / "feature_mapping.csv")
    np.testing.assert_array_equal(f["index"], np.arange(561))
    masks = {family:f.loc[f.family == family,"index"].to_numpy(dtype=int)
             for family in cfg["sensor_masks"]}
    assert len(masks["accelerometer"]) == 345 and len(masks["gyroscope"]) == 213
    conditions = [("clean",0.,-1)]
    conditions += [("gaussian_noise",float(a),int(seed)) for a in cfg["gaussian_noise_std"] for seed in cfg["random_seeds"]]
    conditions += [("random_mask",float(a),int(seed)) for a in cfg["random_mask_fraction"] for seed in cfg["random_seeds"]]
    conditions += [(name+"_mask",len(ix)/561,-1) for name,ix in masks.items()]
    assert len(conditions) == 38
    return conditions,masks


def corrupt(z, condition, severity, seed, masks):
    out = z.copy()
    if condition == "clean":
        return out
    if condition == "gaussian_noise":
        out += severity*np.random.default_rng(seed).standard_normal(z.shape)
    elif condition == "random_mask":
        ix = np.random.default_rng(seed).permutation(z.shape[1])[:round(severity*z.shape[1])]
        out[:,ix] = 0
    elif condition.endswith("_mask"):
        out[:,masks[condition.removesuffix("_mask")]] = 0
    else:
        raise ValueError(condition)
    return out


def fit_frozen_geometry(x,y):
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    pca = PCA(n_components=256,svd_solver="full").fit(z)
    zp = pca.transform(z)
    members = {}
    for d in (128,256):
        c,cov = e10.residual_cov(zp[:,:d],y)
        l = cholesky(cov,lower=True)
        members[f"pca_{d}"] = (l,solve_triangular(l,c.T,lower=True,check_finite=False).T)
    c,cov = e10.residual_cov(z,y)
    cov = cov + .50*np.trace(cov)/cov.shape[0]*np.eye(cov.shape[0])
    l = cholesky(cov,lower=True)
    members["ridge_add_0.50"] = (l,solve_triangular(l,c.T,lower=True,check_finite=False).T)
    return scaler,pca,members


def score_geometry(bundle,q):
    scaler,pca,members = bundle
    z = scaler.transform(q)
    zp = pca.transform(z)
    out = {}
    for name,(l,c) in members.items():
        v = zp[:,:int(name.split("_")[1])] if name.startswith("pca_") else z
        w = solve_triangular(l,v.T,lower=True,check_finite=False).T
        out[name] = cdist(w,c,metric="euclidean").min(axis=1)
    return out


def get_e8_percentile():
    """Reuse only two pure calibration functions from the existing E8 source."""
    path = EXT / "src/e08_knn_calibration.py"
    cfg = json.loads((E8 / "run_config.json").read_text())
    assert cfg["shrinkage_strength"] == 100
    wanted = {"ecdf", "conditional_percentiles"}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n,ast.FunctionDef) and n.name in wanted]
    assert len(nodes)==2 and {n.name for n in nodes}==wanted
    scope={"np":np,"SHRINKAGE":cfg["shrinkage_strength"]}
    module=ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))
    exec(compile(module,str(path),"exec"),scope)
    return scope["conditional_percentiles"]

def metrics(y,pred,novelty,threshold,unknown):
    known = y != unknown
    reject = novelty > threshold
    truth = np.where(known,y,0)
    prediction = np.where(reject,0,pred)
    classes = np.unique(y[known])
    return dict(
        known_acceptance=float((~reject[known]).mean()),
        known_macro_acceptance=float(np.mean([(~reject[y==c]).mean() for c in classes])),
        unknown_recall=float(reject[~known].mean()),
        known_macro_f1=f1_score(truth,prediction,labels=classes,average="macro",zero_division=0),
        known_only_macro_f1=f1_score(y[known],prediction[known],labels=classes,average="macro",zero_division=0),
        open_macro_f1=f1_score(truth,prediction,labels=np.r_[0,classes],average="macro",zero_division=0),
        auroc=roc_auc_score(~known,novelty))


def compare_clean(actual,expected,label,audit,fields=METRICS):
    for field in fields:
        diff=abs(float(actual[field])-float(expected[field]))
        audit.append(dict(check=label,metric=field,absolute_difference=diff))
        assert_close(diff,0,label+" "+field,1e-8)


def robustness():
    verify_freeze()
    old = pd.read_csv(E10 / "test_loco_metrics_harmonized.csv")
    old = old[np.isclose(old.target,TARGET)]
    assert len(old) == 120 and not old.duplicated(["unknown_class","detector"]).any()
    prev8 = pd.read_csv(E8 / "loco_metrics.csv")
    prev8 = prev8[(prev8.method=="knn_conditional_percentile")&np.isclose(prev8.target,TARGET)]
    assert len(prev8)==12
    base = pd.read_csv(E0 / "recomputed_loco_metrics.csv")
    base = base[(base.method=="B")&np.isclose(base.target,TARGET)]
    assert len(base)==12
    chosen = pd.read_csv(E10 / "selected_rules.csv")
    specs = json.loads((E10 / "candidate_specs.json").read_text())
    conditions,masks = conditions_and_masks()
    raw=e10.raw_root()
    x,y,s=e10.load_split(raw,"train")
    xt,yt,st=e10.load_split(raw,"test")
    assert not np.intersect1d(s,st).size
    ns=e10.get_b_functions(e10.git_file(e10.NOTEBOOK))
    e8_rank=get_e8_percentile()
    settings=e10.read_settings(e10.git_file(e10.SETTINGS_FILE))
    b_lr_paths={u:e10.B/"models/lr"/f"unknown_{u:02d}.joblib" for u in e10.CLASSES}
    # Only include original B classifier if every saved final model is available.
    has_b_lr=all(p.is_file() for p in b_lr_paths.values())
    E11.mkdir(parents=True,exist_ok=True)
    if any(E11.iterdir()):
        raise FileExistsError(f"{E11} is not empty; will not overwrite.")
    e10.write_json(E11/"run_config.json",dict(
        primary_target=TARGET,conditions=conditions,
        source="E6 exact corruption definitions and seeds",
        classifier="Frozen Part A for all new gates; optional frozen original B",
        e8_method="Exact original E8 ecdf and conditional_percentiles functions, shrinkage 100",
        e8_source_sha256=digest(EXT/"src/e08_knn_calibration.py"),
        selection="No model/detector choice or threshold adjustment on corrupted data",
        geometry="Reconstructed once per LOCO from clean known Train; E10 scoring definition",
        knn="Reconstructed once per LOCO using pinned original B notebook and settings",
        has_all_original_B_LR_models=has_b_lr,
        original_b_note="If models absent, knn_raw is A classifier with original B gate, not original B classifier",
        e10_selection_sha256=digest(E10/"selected_rules.csv"),
        reference_e6_sha256=digest(E6/"loco_metrics.csv"),
        e10_harmonized_sha256=digest(E10/"test_loco_metrics_harmonized.csv"),
        e8_clean_reference_sha256=digest(E8/"loco_metrics.csv"),
        reference_e6_known_macro_acceptance="Not saved by E6; historical rows leave it missing"))
    print(f"E11: {len(conditions)} conditions x 12 LOCO folds; fixed 95% target")
    print(f"Original B classifier robustness available: {has_b_lr}")
    out_rows=[]; audit=[]
    start=time.perf_counter()
    new_methods=ANCHORS+["e10_balanced","e10_recall","e8_knn_conditional_percentile"]+(["original_B"] if has_b_lr else [])
    for u in e10.CLASSES:
        begin=time.perf_counter()
        print(f"LOCO {u:02d}",flush=True)
        op,tp,oof,expected,_=e10.outer_scores(u,x,y,s,xt,yt,st)
        known=y!=u
        a=joblib.load(e10.A/f"unknown_{u:02d}_final.joblib")["lr"]
        scaler=a.named_steps["standardscaler"]
        lr=a.named_steps["logisticregression"]
        np.testing.assert_allclose(scaler.mean_,x[known].mean(axis=0),rtol=1e-10,atol=1e-10)
        zt=scaler.transform(xt)
        geo=fit_frozen_geometry(x[known],y[known])
        setting=settings[u]
        aux=ns["needs_pca"](setting)
        ref=ns["fit_reference"](x[known],y[known],s[known],lda_shrinkage=.05,pca_components=48,fit_auxiliary=aux)
        b_lr=joblib.load(b_lr_paths[u])["pipeline"] if has_b_lr else None
        choices={a:a for a in ANCHORS}
        for row in chosen[chosen.outer_unknown==u].itertuples():
            choices[f"e10_{row.objective}"]=row.candidate
        assert len(choices)==10
        needed={key:specs[key] for key in set(choices.values())}
        e8_o=e8_rank(oof["knn"],op,oof["knn"],op)
        thresholds={}
        loco_rows=[]
        for i,(condition,severity,seed) in enumerate(conditions,1):
            z=corrupt(zt,condition,severity,seed,masks)
            q=xt if condition=="clean" else scaler.inverse_transform(z)
            probs=lr.predict_proba(z)
            pred=lr.classes_[probs.argmax(axis=1)]
            scores={"msp":1-probs.max(axis=1),
                    "entropy":-np.sum(probs*np.log(np.clip(probs,1e-15,1)),axis=1),
                    **score_geometry(geo,q)}
            evidence=ns["query"](ref,q) if aux else ns["reference_features"](ref,q)
            scores["knn"]=ns["score_gate_features"](evidence,setting)
            if condition=="clean":
                np.testing.assert_array_equal(pred,tp)
                for key in e10.COMPONENTS:
                    diff=float(np.max(np.abs(scores[key]-expected[key])))
                    audit.append(dict(check=f"LOCO{u:02d}_score_{key}",metric="score",absolute_difference=diff))
                    # B score parity also accommodates insignificant historical
                    # library numerical differences. Metric parity below is strict.
                    assert_close(diff,0,f"clean {key}",1e-4)
            score_pairs={k:(a,b) for k,a,b in e10.transformed_scores(oof,op,scores,pred,needed)}
            for method,candidate in choices.items():
                cal,novelty=score_pairs[candidate]
                if condition=="clean":
                    thresholds[method]=float(np.quantile(cal,TARGET))
                result=metrics(yt,pred,novelty,thresholds[method],u)
                if condition=="clean":
                    row=old[(old.unknown_class==u)&(old.detector==method)].iloc[0]
                    assert_close(thresholds[method],row.threshold,f"LOCO{u:02d} {method} threshold")
                    compare_clean(result,row,f"LOCO{u:02d}_E10_{method}",audit)
                loco_rows.append(dict(unknown_class=u,condition=condition,severity=severity,seed=seed,
                                      detector=method,target=TARGET,source="E11_recomputed",**result))
            ename="e8_knn_conditional_percentile"
            e8_t=e8_rank(oof["knn"],op,scores["knn"],pred)
            if condition=="clean":
                thresholds[ename]=float(np.quantile(e8_o,TARGET))
            result=metrics(yt,pred,e8_t,thresholds[ename],u)
            if condition=="clean":
                row=prev8[prev8.unknown_class==u].iloc[0]
                compare_clean(result,row,f"LOCO{u:02d}_E8",audit)
            loco_rows.append(dict(unknown_class=u,condition=condition,severity=severity,seed=seed,
                                  detector=ename,target=TARGET,source="E11_recomputed",**result))
            if b_lr is not None:
                bp=b_lr.predict(q)
                result=metrics(yt,bp,scores["knn"],thresholds["knn_raw"],u)
                if condition=="clean":
                    row=base[base.unknown_class==u].iloc[0]
                    compare_clean(result,row,f"LOCO{u:02d}_original_B",audit,
                                  fields=["known_acceptance","unknown_recall","known_macro_f1","open_macro_f1","auroc"])
                loco_rows.append(dict(unknown_class=u,condition=condition,severity=severity,seed=seed,
                                      detector="original_B",target=TARGET,source="E11_recomputed",**result))
            if i == 1:
                print("  Clean score and E8/E10 metric reproduction: PASS",flush=True)
            if i%10==0 or i==len(conditions):
                print(f"  {i}/{len(conditions)} conditions",flush=True)
        assert len(loco_rows)==len(conditions)*len(new_methods)
        out_rows.extend(loco_rows)
        # Checkpoint only new directory; each LOCO file is unique.
        write_new(pd.DataFrame(loco_rows),E11/f"loco_{u:02d}.csv")
        print(f"  LOCO elapsed: {time.perf_counter()-begin:.1f}s",flush=True)
    df=pd.DataFrame(out_rows)
    assert len(df)==12*38*len(new_methods)
    assert not df.duplicated(["unknown_class","condition","severity","seed","detector"]).any()
    write_new(df,E11/"new_loco_metrics.csv")
    write_new(pd.DataFrame(audit),E11/"clean_reproduction_audit.csv")
    # Existing E6 outcomes are imported rather than rerunning expensive OCSVMs.
    hist=pd.read_csv(E6/"loco_metrics.csv")
    hist=hist[np.isclose(hist.target,TARGET)&hist.detector.isin(HISTORIC)].copy()
    assert len(hist)==12*38*len(HISTORIC)
    hist["detector"]=hist.detector.map(HISTORIC)
    hist["source"]="E6_archived"
    hist["known_macro_acceptance"]=np.nan  # E6 did not save class-wise acceptance.
    keys=["unknown_class","condition","severity","seed","target"]
    refkeys=df[df.detector=="msp_raw"][keys].sort_values(keys).reset_index(drop=True)
    for name in HISTORIC.values():
        hk=hist[hist.detector==name][keys].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(refkeys,hk,check_dtype=False,atol=1e-12,rtol=0)
    # Normalize serialization-level floating-point differences in sensor fractions.
    df["severity"] = df["severity"].round(12)
    hist["severity"] = hist["severity"].round(12)
    combined=pd.concat([df,hist[df.columns]],ignore_index=True)
    assert not combined.duplicated(["unknown_class","condition","severity","seed","detector","target"]).any()
    write_new(combined,E11/"combined_loco_metrics.csv")
    # Average seeds per LOCO, then average all 12 LOCO experiments equally.
    groupkeys=["unknown_class","condition","severity","detector","target","source"]
    seedavg=combined.groupby(groupkeys,as_index=False)[METRICS].mean()
    write_new(seedavg,E11/"seed_averaged_loco_metrics.csv")
    summary=seedavg.groupby(groupkeys[1:],as_index=False)[METRICS].mean()
    clean=summary[summary.condition=="clean"][["detector","open_macro_f1","known_acceptance","unknown_recall"]].rename(
        columns={m:m+"_clean" for m in ["open_macro_f1","known_acceptance","unknown_recall"]})
    summary=summary.merge(clean,on="detector",validate="many_to_one")
    for m in ["open_macro_f1","known_acceptance","unknown_recall"]:
        summary[m+"_delta"]=summary[m]-summary[m+"_clean"]
    write_new(summary,E11/"robustness_summary.csv")
    representative=summary[((summary.condition=="clean")|
          ((summary.condition=="gaussian_noise")&summary.severity.isin([.10,.20,.50]))|
          ((summary.condition=="random_mask")&summary.severity.isin([.10,.25,.50]))|
          summary.condition.isin(["accelerometer_mask","gyroscope_mask"]))]
    fields=["condition","severity","detector","known_acceptance","known_macro_acceptance","unknown_recall","open_macro_f1","open_macro_f1_delta","source"]
    write_new(representative[fields],E11/"primary_robustness_table.csv")
    print("\nE11 OPEN-SET MACRO-F1 COMPARISON")
    pivot=representative.pivot(index="detector",columns=["condition","severity"],values="open_macro_f1")
    print(pivot.round(4).to_string())
    print("\nE11 CLEAN SUMMARY (95% TARGET)")
    print(summary[summary.condition=="clean"][["detector",*METRICS]].sort_values("open_macro_f1",ascending=False).round(4).to_string(index=False))
    print(f"New evaluations: {len(df)}; reused E6 evaluations: {len(hist)}")
    print(f"Total elapsed seconds: {time.perf_counter()-start:.2f}")
    print("E11: COMPLETE")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",required=True,choices=["harmonize","robustness"])
    args=parser.parse_args()
    if args.phase=="harmonize":
        harmonize()
    else:
        robustness()


if __name__=="__main__":
    main()
