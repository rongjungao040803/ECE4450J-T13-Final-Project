#!/usr/bin/env python3
"""E16: controlled 2x2 clean/augmented training x clean/mixed calibration.

Use only official Train for development. Sensor-aware calibration is a separate
deployment control, using known sensor availability, not noise/mask severity.
E15 source/models are immutable; new outputs only under results/16_corruption_aware.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import e15_sensor_experts as e

OUT = e.EXT / "results/16_corruption_aware"
E15 = e.OUT
FAMILIES = ("lr", "mlp")
TARGET = .95
NOISE = (.05, .10, .20, .50)
MASK = (.10, .25, .50)
TEST_SEEDS = (42, 43, 44, 45, 46)
BANDS = ("clean", "noise", "random", "accel", "gyro")
REGIMES = ("clean", "augmented")
CALIBRATIONS = ("clean", "mixed", "availability")
METHODS = {
    "lr": ("global_confidence", "conditional_confidence", "conditional_pca",
           "max_confidence_pca"),
    "mlp": ("global_confidence", "conditional_confidence", "conditional_pca",
            "max_confidence_pca", "conditional_embedding", "max_confidence_embedding"),
}


def seed(u, fold, phase):
    # No test-seed overlap; deterministic independent fit and calibration RNGs.
    return (120000 if phase == "fit" else 230000) + 100*u + fold


def sensor_view(z, available, masks):
    out = np.zeros_like(z)
    out[:, masks[available]] = z[:, masks[available]]
    return out


def noisy(z, rng, levels):
    return z + rng.normal(size=z.shape) * np.asarray(levels).reshape(-1, 1)


def random_mask(z, rng, levels):
    # Independent Bernoulli masking per window/feature. Fractions are expected.
    return np.where(rng.random(z.shape) < np.asarray(levels).reshape(-1, 1), 0., z)


def partial_views(z, rng):
    n = len(z)
    return (
        noisy(z, rng, rng.choice(NOISE, size=n)),
        random_mask(z, rng, rng.choice(MASK, size=n)),
    )


def augment(z, y, masks, rng):
    n = len(z)
    a, b = partial_views(z, rng)
    choose_noise = rng.random(n) < .5
    partial = np.where(choose_noise[:, None], a, b)
    choose_accel = rng.random(n) < .5
    sensor = np.where(choose_accel[:, None],
                      sensor_view(z, "accel", masks),
                      sensor_view(z, "gyro", masks))
    # Exactly one clean, one partially corrupted, one sensor-loss view per row.
    # Same labels, all from fit subjects and known activities.
    return np.concatenate((z, partial, sensor)), np.tile(y, 3)


def keep_families(bundle):
    return {**bundle, "models": {k: bundle["models"][k] for k in FAMILIES}}


def augmented_bundle(x, y, cfg, masks, rng):
    scaler = StandardScaler().fit(x)
    z, ya = augment(scaler.transform(x), y, masks, rng)
    widths, alpha = e.MLP_GRID[cfg["mlp"]]
    models = {
        "lr": LogisticRegression(C=cfg["lr_C"], solver="lbfgs", max_iter=2000,
                                 random_state=e.SEED),
        "mlp": MLPClassifier(hidden_layer_sizes=widths, alpha=alpha,
                             max_iter=350, random_state=e.SEED, early_stopping=False),
    }
    for model in models.values():
        model.fit(z, ya)
        assert np.array_equal(model.classes_, np.unique(y))
    pca = PCA(n_components=min(128, z.shape[1], len(z)-1),
              svd_solver="randomized", random_state=e.SEED)
    pg = e.fit_geometry(pca.fit_transform(z), ya)
    h = e.embedding(models["mlp"], z)
    es = StandardScaler().fit(h)
    eg = e.fit_geometry(es.transform(h), ya)
    return {"scaler": scaler, "models": models, "pca": pca, "pg": pg,
            "embedding_scaler": es, "eg": eg}


def score_z(bundle, z):
    return e.score_bundle(bundle, bundle["scaler"].inverse_transform(z))


def all_cal_views(bundle, x, masks, rng):
    z = bundle["scaler"].transform(x)
    noise, mask = partial_views(z, rng)
    return {
        "clean": e.score_bundle(bundle, x),
        "noise": score_z(bundle, noise),
        "random": score_z(bundle, mask),
        "accel": e.score_bundle(bundle, e.available_query(bundle, x, "full", "accel", masks)),
        "gyro": e.score_bundle(bundle, e.available_query(bundle, x, "full", "gyro", masks)),
    }


def concat_banks(views, names):
    return {f: {"pred": np.concatenate([views[n][f]["pred"] for n in names]),
                "scores": {k: np.concatenate([views[n][f]["scores"][k] for n in names])
                           for k in views[names[0]][f]["scores"]}}
            for f in FAMILIES}


def cal_banks(views):
    return {
        "clean": views["clean"],
        "mixed": concat_banks(views, BANDS),
        "both_available": concat_banks(views, ("clean", "noise", "random")),
        "accel": views["accel"],
        "gyro": views["gyro"],
    }


def validate_e15(raw, mapping):
    reg = json.loads((E15 / "registration.json").read_text())
    freeze = json.loads((E15 / "freeze.json").read_text())
    assert reg["source_sha256"] == e.sha(Path(e.__file__))
    assert reg["mapping_sha256"] == e.sha(e.MAPPING)
    assert freeze["registration_sha256"] == e.sha(E15 / "registration.json")
    assert freeze["feature_mapping_sha256"] == e.sha(E15 / "feature_dependency_mapping.csv")
    for f, h in reg["train_sha256"].items():
        assert e.sha(raw / "Train" / f) == h, f
    assert set(freeze["models_sha256"]) == {f"unknown_{u:02d}.joblib" for u in e.CLASSES}
    for name, digest in freeze["models_sha256"].items():
        assert e.sha(E15 / "model_cache" / name) == digest, name
    return reg, freeze


def registration(raw, mapping):
    previous, freeze = validate_e15(raw, mapping)
    return {
        "experiment": "E16 matched corruption-aware training and calibration",
        "source_sha256": e.sha(Path(__file__)),
        "e15_source_sha256": e.sha(Path(e.__file__)),
        "e15_registration_sha256": e.sha(E15 / "registration.json"),
        "e15_freeze_sha256": e.sha(E15 / "freeze.json"),
        "configurations": previous["configurations"],
        "train_sha256": previous["train_sha256"],
        "feature_mapping_sha256": previous["mapping_sha256"],
        "families": list(FAMILIES),
        "training": {
            "clean": "Frozen E15 full model; reconstruct same grouped folds for corrupted OOF",
            "augmented": "3x known fit rows: clean + partial noise/mask + single-sensor view",
            "partial": "50% Gaussian, 50% Bernoulli feature masking; uniform listed severities per row",
            "sensor": "50% accel-only, 50% gyro-only; random per row",
            "standardization": "Fit clean known fit rows only; mean replacement = standardized zero",
            "geometry": "PCA and embedding geometry trained on same views as classifier",
        },
        "calibration": {
            "clean": "OOF clean only",
            "mixed": "Five equal blocks: clean, random-severity noise, random-severity mask, accel-only, gyro-only",
            "availability": "OOF accel-only or gyro-only if sensor unavailable; else clean+noise+random mask",
            "note": "Never use true evaluation class or test corruption severity for calibration routing",
        },
        "fit_seed_base": 120000, "cal_seed_base": 230000,
        "test_seeds": list(TEST_SEEDS), "noise_std": list(NOISE),
        "mask_probability": list(MASK), "known_acceptance_target": TARGET,
        "methods": {k: list(v) for k, v in METHODS.items()},
        "note": "Historical official test informed design; fixed 95% comparison is exploratory. "
                "E15 single-sensor reference is directly matched; partial masking uses new "
                "Bernoulli-per-feature protocol and is not asserted identical to E6/E12.",
    }


def verify_checkpoint(b, u, reg_hash, y, s):
    assert b["unknown_class"] == u and b["registration_sha256"] == reg_hash
    rows = np.flatnonzero(y != u)
    assert np.array_equal(b["known_rows"], rows)
    assert np.array_equal(b["known_y"], y[rows])
    assert np.array_equal(b["known_subjects"], s[rows])
    assert set(b["cal"]) == set(REGIMES)


def develop_one(x, y, s, u, cfg, masks, reg_hash, old):
    keep = np.flatnonzero(y != u)
    xx, yy, ss = x[keep], y[keep], s[keep]
    assert np.array_equal(old["known_rows"], keep)
    assert np.array_equal(old["known_y"], yy)
    assert np.array_equal(old["known_subjects"], ss)
    assert old["config"] == cfg
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=e.SEED).split(xx, yy, ss))
    views = {r: {band: {} for band in BANDS} for r in REGIMES}
    covered = np.zeros(len(yy), int)
    audit = []
    for fold, (tr, va) in enumerate(folds, 1):
        assert not np.intersect1d(ss[tr], ss[va]).size
        assert np.array_equal(np.unique(yy[tr]), np.unique(yy))
        covered[va] += 1
        # Same E15 implementation/order, including the SVM fit, for exact anchor parity.
        fit_x = xx[tr][:, masks["full"]]
        clean = keep_families(e.fit_bundle(fit_x, yy[tr], cfg))
        robust = augmented_bundle(fit_x, yy[tr], cfg, masks,
                                  np.random.default_rng(seed(u, fold, "fit")))
        np.testing.assert_allclose(clean["scaler"].mean_, robust["scaler"].mean_, atol=0, rtol=0)
        for regime, bundle in (("clean", clean), ("augmented", robust)):
            v = all_cal_views(bundle, xx[va], masks,
                              np.random.default_rng(seed(u, fold, "cal")))
            for band, result in v.items():
                e.place(views[regime][band], va, result, len(yy))
            audit.append({"unknown_class": u, "fold": fold, "training": regime,
                          "fit_original_rows": len(tr), "fit_effective_rows": len(tr)*(3 if regime=="augmented" else 1),
                          "validation_rows": len(va),
                          "fit_subjects": ",".join(map(str, sorted(np.unique(ss[tr])))),
                          "validation_subjects": ",".join(map(str, sorted(np.unique(ss[va])))),
                          "withheld_in_fit": int((yy[tr] == u).sum())})
        print(f"    fold {fold}/3 complete", flush=True)
    assert np.all(covered == 1)
    # Reconstructed full control must match E15 OOF scores for all 3 exact views.
    parity = []
    for band, key in (("clean", "full_clean"), ("accel", "full_accel"), ("gyro", "full_gyro")):
        for f in FAMILIES:
            ref = old["banks"][key][f]
            got = views["clean"][band][f]
            np.testing.assert_array_equal(ref["pred"], got["pred"])
            for k, v in ref["scores"].items():
                np.testing.assert_allclose(v, got["scores"][k], rtol=1e-6, atol=1e-6,
                                           err_msg=f"E15 OOF LOCO {u} {band} {f} {k}")
                parity.append({"unknown_class": u, "band": band, "classifier": f, "score": k,
                               "max_absolute_difference": float(np.max(np.abs(v-got["scores"][k])))})
            # Reuse archived exact values after reconstruction parity.
            views["clean"][band][f] = ref
    dev = []
    for regime in REGIMES:
        for band, bank in views[regime].items():
            for f, d in bank.items():
                assert np.isin(d["pred"], np.unique(yy)).all()
                assert all(np.isfinite(v).all() for v in d["scores"].values())
                dev.append({"unknown_class": u, "training": regime, "band": band, "classifier": f,
                            "known_closed_accuracy": float((d["pred"]==yy).mean()),
                            "known_closed_macro_f1": float(f1_score(yy, d["pred"],
                                                                   average="macro", zero_division=0))})
    final = augmented_bundle(xx[:, masks["full"]], yy, cfg, masks, np.random.default_rng(seed(u, 0, "fit")))
    return {"unknown_class": u, "registration_sha256": reg_hash,
            "known_rows": keep, "known_y": yy, "known_subjects": ss,
            "config": cfg, "cal": {r: cal_banks(views[r]) for r in REGIMES},
            "augmented_bundle": final, "audit": audit, "parity": parity, "dev": dev}


def develop(raw, masks, reg, only):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "registration.json"
    if p.exists():
        assert json.loads(p.read_text()) == reg, "Registration changed; preserve prior data"
    else:
        assert not any(OUT.iterdir()), "New E16 directory required"
        e.write_json(p, reg)
    rg = e.sha(p)
    cache = OUT / "model_cache"
    cache.mkdir(exist_ok=True)
    x, y, s = e.load_split(raw, "train")
    for u in only:
        fname = f"unknown_{u:02d}.joblib"
        dest = cache / fname
        if dest.exists():
            old = joblib.load(dest)
            verify_checkpoint(old, u, rg, y, s)
            print(f"LOCO {u:02d}: valid checkpoint reused")
            del old
            continue
        print(f"DEVELOP LOCO {u:02d}: {reg['configurations'][str(u)]}", flush=True)
        start = time.perf_counter()
        prev = joblib.load(E15 / "model_cache" / fname)
        b = develop_one(x, y, s, u, reg["configurations"][str(u)], masks, rg, prev)
        tmp = dest.with_suffix(".joblib.tmp")
        joblib.dump(b, tmp, compress=3)
        tmp.replace(dest)
        del prev, b
        print(f"  E15 OOF parity: PASS; checkpoint saved in {time.perf_counter()-start:.1f}s", flush=True)
    paths = [cache / f"unknown_{u:02d}.joblib" for u in e.CLASSES]
    print(f"Development checkpoints: {sum(p.exists() for p in paths)}/12")
    if not all(p.exists() for p in paths):
        print("E16 DEVELOPMENT CHECKPOINT: COMPLETE")
        return
    if (OUT / "freeze.json").exists():
        print("E16 freeze already exists; no overwrite")
        return
    audit, parity, dev, digests = [], [], [], {}
    for u, path in zip(e.CLASSES, paths):
        b = joblib.load(path)
        verify_checkpoint(b, u, rg, y, s)
        audit.extend(b["audit"]); parity.extend(b["parity"]); dev.extend(b["dev"])
        digests[path.name] = e.sha(path)
        del b
    assert len(audit) == 72 and len(dev) == 240
    e.write_csv(OUT / "split_audit.csv", pd.DataFrame(audit))
    e.write_csv(OUT / "e15_oof_parity.csv", pd.DataFrame(parity))
    df = pd.DataFrame(dev)
    e.write_csv(OUT / "development_loco_metrics.csv", df)
    summary = df.groupby(["training", "band", "classifier"], as_index=False)[
        ["known_closed_accuracy", "known_closed_macro_f1"]].mean()
    e.write_csv(OUT / "development_summary.csv", summary)
    e.write_json(OUT / "freeze.json", {
        "registration_sha256": rg, "models_sha256": digests,
        "development_summary_sha256": e.sha(OUT / "development_summary.csv"),
        "oof_parity_sha256": e.sha(OUT / "e15_oof_parity.csv"),
    })
    print(summary.round(4).to_string(index=False))
    print("E16 DEVELOPMENT FREEZE: PASS")


def conditions(masks):
    n = len(masks["full"])
    c = [("clean", 0., -1, "both_available")]
    c += [("gaussian_noise", a, k, "both_available") for a in NOISE for k in TEST_SEEDS]
    c += [("random_mask", a, k, "both_available") for a in MASK for k in TEST_SEEDS]
    c += [("accelerometer_mask", (n-len(masks["gyro"]))/n, -1, "gyro"),
          ("gyroscope_mask", (n-len(masks["accel"]))/n, -1, "accel")]
    assert len(c) == 38
    return c


def corrupted_test(bundle, x, condition, severity, k, masks):
    if condition == "clean":
        return x
    if condition in ("accelerometer_mask", "gyroscope_mask"):
        avail = "gyro" if condition == "accelerometer_mask" else "accel"
        return e.available_query(bundle, x, "full", avail, masks)
    z = bundle["scaler"].transform(x)
    rng = np.random.default_rng(k)
    zz = noisy(z, rng, np.full(len(z), severity)) if condition == "gaussian_noise" else \
         random_mask(z, rng, np.full(len(z), severity))
    return bundle["scaler"].inverse_transform(zz)


def evaluate_one(b, old, xt, yt, u, masks, only_conditions=None):
    bundles = {"clean": keep_families(old["bundles"]["full"]),
               "augmented": b["augmented_bundle"]}
    np.testing.assert_allclose(bundles["clean"]["scaler"].mean_,
                               bundles["augmented"]["scaler"].mean_, atol=0, rtol=0)
    np.testing.assert_allclose(bundles["clean"]["scaler"].scale_,
                               bundles["augmented"]["scaler"].scale_, atol=0, rtol=0)
    rows = []
    cc = conditions(masks) if only_conditions is None else only_conditions
    for condition, severity, k, avail in cc:
        for regime, bundle in bundles.items():
            q = corrupted_test(bundle, xt, condition, severity, k, masks)
            t_bank = e.score_bundle(bundle, q)
            for caltype in CALIBRATIONS:
                key = avail if caltype == "availability" else caltype
                for family in FAMILIES:
                    o, t = b["cal"][regime][key][family], t_bank[family]
                    for method, cal, score in e.detector_scores(o, t, family):
                        if method not in METHODS[family]:
                            continue
                        threshold = float(np.quantile(cal, TARGET))
                        reject = score > threshold
                        rows.append({"unknown_class": u, "condition": condition, "severity": severity,
                                     "seed": k, "training": regime, "calibration": caltype,
                                     "classifier": family, "detector": method, "target": TARGET,
                                     "threshold": threshold, "oof_acceptance": float((cal<=threshold).mean()),
                                     **e.metrics(yt, t["pred"], reject, score, u)})
    df = pd.DataFrame(rows)
    assert len(df) == len(cc)*2*3*10
    assert not df.duplicated(["unknown_class", "condition", "severity", "seed",
                             "training", "calibration", "classifier", "detector"]).any()
    return df


def check_e15_test_parity(df, refs):
    keys = ["unknown_class", "classifier", "detector"]
    fields = ["known_acceptance", "known_macro_acceptance", "unknown_recall",
              "closed_known_accuracy", "known_macro_f1", "open_macro_f1", "auroc", "oof_acceptance"]
    out = []
    combos = [
        ("clean", "clean", "clean_full"),
        ("accelerometer_mask", "clean", "gyro_only_frozen"),
        ("gyroscope_mask", "clean", "accel_only_frozen"),
        ("accelerometer_mask", "availability", "gyro_only_recalibrated"),
        ("gyroscope_mask", "availability", "accel_only_recalibrated"),
    ]
    for condition, cal, scenario in combos:
        a = df[(df.training=="clean") & (df.condition==condition) &
               (df.calibration==cal)].set_index(keys).sort_index()
        r = refs[(refs.scenario==scenario) & np.isclose(refs.target,TARGET)].set_index(keys).loc[a.index]
        assert a.index.is_unique and r.index.is_unique
        for metric in fields:
            diff = (a[metric]-r[metric]).abs()
            assert diff.max() < 1e-8, (scenario, metric, diff.max())
            out.append({"scenario": scenario, "metric": metric,
                        "max_absolute_difference": float(diff.max()), "rows": len(diff)})
    return pd.DataFrame(out)


def test(raw, masks, reg):
    p = OUT / "registration.json"
    assert json.loads(p.read_text()) == reg, "Registration changed"
    f = json.loads((OUT / "freeze.json").read_text())
    assert f["registration_sha256"] == e.sha(p)
    assert f["development_summary_sha256"] == e.sha(OUT / "development_summary.csv")
    assert f["oof_parity_sha256"] == e.sha(OUT / "e15_oof_parity.csv")
    cache = OUT / "model_cache"
    assert set(f["models_sha256"]) == {f"unknown_{u:02d}.joblib" for u in e.CLASSES}
    for name, digest in f["models_sha256"].items():
        assert e.sha(cache/name) == digest, name
    assert not (OUT / "test_summary.csv").exists(), "Test already completed"
    _, y, s = e.load_split(raw, "train")
    xt, yt, st = e.load_split(raw, "test")
    assert not np.intersect1d(s,st).size
    refs = pd.read_csv(E15 / "test_loco_metrics.csv")
    checkpoints = OUT / "test_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    frames = []
    for u in e.CLASSES:
        start = time.perf_counter()
        name = f"unknown_{u:02d}.joblib"
        dest = checkpoints / f"unknown_{u:02d}.csv"
        receipt = checkpoints / f"unknown_{u:02d}.json"
        if dest.exists() and receipt.exists():
            r = json.loads(receipt.read_text())
            assert r == {"freeze_sha256": e.sha(OUT/"freeze.json"), "csv_sha256": e.sha(dest)}
            df = pd.read_csv(dest)
            assert len(df)==2280 and (df.unknown_class==u).all()
            check_e15_test_parity(df, refs)
            print(f"TEST LOCO {u:02d}: checkpoint reused")
        else:
            b = joblib.load(cache/name)
            old = joblib.load(E15/"model_cache"/name)
            verify_checkpoint(b, u, f["registration_sha256"], y,s)
            df = evaluate_one(b, old, xt, yt, u, masks)
            assert len(df)==2280
            check_e15_test_parity(df, refs)
            e.write_csv(dest, df)
            e.write_json(receipt, {"freeze_sha256": e.sha(OUT/"freeze.json"), "csv_sha256": e.sha(dest)})
            del b,old
            print(f"TEST LOCO {u:02d}: 2280 rows; E15 parity PASS; {time.perf_counter()-start:.1f}s", flush=True)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    assert len(df)==27360
    parity = check_e15_test_parity(df, refs)
    e.write_csv(OUT / "e15_test_parity.csv", parity)
    e.write_csv(OUT / "test_loco_metrics.csv", df)
    fields = ["known_acceptance","known_macro_acceptance","unknown_recall","closed_known_accuracy",
              "known_macro_f1","open_macro_f1","auroc","oof_acceptance"]
    keys = ["condition","severity","training","calibration","classifier","detector","target"]
    # Equal seed weights within LOCO, then equal LOCO weights.
    by_loco = df.groupby(["unknown_class"]+keys,as_index=False)[fields].mean()
    summary = by_loco.groupby(keys,as_index=False)[fields].mean()
    e.write_csv(OUT / "test_summary.csv", summary)
    # E15 expert reference under the exact same mask and classifier/detector.
    ref = refs[np.isclose(refs.target,TARGET) & refs.scenario.isin(["accel_only_expert","gyro_only_expert"])].copy()
    ref["condition"] = np.where(ref.scenario=="accel_only_expert","gyroscope_mask","accelerometer_mask")
    ref = ref.groupby(["condition","classifier","detector"],as_index=False)[fields].mean()
    z = summary[(summary.training=="augmented") & (summary.calibration=="availability") &
                summary.condition.isin(["accelerometer_mask","gyroscope_mask"])]
    comp = z.merge(ref,on=["condition","classifier","detector"],suffixes=("_unified","_expert"),validate="one_to_one")
    assert len(comp)==20
    e.write_csv(OUT/"expert_comparison.csv",comp)
    # Deliberately fixed detector and four principal controls, not Test-optimized.
    keep = summary.detector.eq("max_confidence_pca")
    shown = summary[keep]
    for metric in ("open_macro_f1","unknown_recall","known_macro_acceptance","closed_known_accuracy"):
        print("\n"+metric.upper())
        print(shown.pivot(index=["classifier","training","calibration"],
                          columns=["condition","severity"],values=metric).round(4).to_string())
    print("\nE16 E15 TEST PARITY: PASS")
    print("E16 TEST COVERAGE: 27360/27360 PASS")
    print("E16 COMPLETE")


def self_test():
    rng = np.random.default_rng(42)
    y = np.tile(np.arange(1,5),30)
    s = np.repeat(np.arange(30),4)
    x = rng.normal(size=(len(y),18))+y[:,None]*rng.normal(size=18)
    masks = {"full":np.arange(18),"accel":np.arange(10),"gyro":np.arange(10,16)}
    cfg={"lr_C":.1,"mlp":"mlp64","svm":"svm1"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old=e.develop_one(x,y,s,4,cfg,masks,"synthetic")
        b=develop_one(x,y,s,4,cfg,masks,"synthetic",old)
    cc = conditions(masks)
    # Exercise all 38 conditions. Use separate synthetic subjects for query.
    yt=np.tile(np.arange(1,5),5)
    xt=rng.normal(size=(len(yt),18))+yt[:,None]*rng.normal(size=18)
    df=evaluate_one(b,old,xt,yt,4,masks,cc)
    assert len(df)==2280
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()
    ref=e.evaluate_one(old,xt,yt,4,masks)
    check_e15_test_parity(df,ref)
    print("E16 SYNTHETIC SELF-TEST AND E15 PARITY: PASS")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",required=True,choices=["self-test","develop","test"])
    ap.add_argument("--only",type=int,nargs="+",choices=e.CLASSES,default=list(e.CLASSES))
    args=ap.parse_args()
    if args.phase=="self-test":
        self_test()
        return
    assert (e.ROOT/".git").exists(),"Run from project root"
    raw=e.raw_root()
    mapping,masks=e.corrected_mapping(pd.read_csv(e.MAPPING))
    reg=registration(raw,mapping)
    if args.phase=="develop":
        develop(raw,masks,reg,args.only)
    else:
        assert args.only==list(e.CLASSES),"Official test evaluates all 12 LOCO"
        test(raw,masks,reg)

if __name__=="__main__":
    main()
