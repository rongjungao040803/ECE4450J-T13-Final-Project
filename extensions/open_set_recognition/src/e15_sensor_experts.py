#!/usr/bin/env python3
"""E15: matched sensor-specific open-set experts and mask-aware calibration.

Run from the project root. Development reads official Train only. Test requires
the completed freeze. All outputs are new, under results/15_sensor_experts.
Sensor availability is supplied by the experiment, not inferred from values.
"""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
OUT = EXT / "results/15_sensor_experts"
E13 = EXT / "results/13_nonlinear_representation"
A = EXT / "results/02_alternative_novelty_scores/model_cache"
MAPPING = EXT / "results/06_sensor_robustness/feature_mapping.csv"
CLASSES = tuple(range(1, 13))
FAMILIES = ("lr", "mlp", "svm")
MODES = ("full", "accel", "gyro")
TARGETS = (.90, .95, .98)
SEED = 42
SHRINK = 100
MAP_BANKS = {
    "full_clean": ("full", "full"),
    "full_accel": ("full", "accel"),
    "full_gyro": ("full", "gyro"),
    "expert_accel": ("accel", "accel"),
    "expert_gyro": ("gyro", "gyro"),
}
# Scenario -> (calibration bank, evaluation bank)
SCENARIOS = {
    "clean_full": ("full_clean", "full_clean"),
    "accel_only_frozen": ("full_clean", "full_accel"),
    "accel_only_recalibrated": ("full_accel", "full_accel"),
    "accel_only_expert": ("expert_accel", "expert_accel"),
    "gyro_only_frozen": ("full_clean", "full_gyro"),
    "gyro_only_recalibrated": ("full_gyro", "full_gyro"),
    "gyro_only_expert": ("expert_gyro", "expert_gyro"),
}
DETECTORS = {
    "global_confidence": ("confidence",),
    "conditional_confidence": ("confidence",),
    "global_pca": ("pca",),
    "conditional_pca": ("pca",),
    "max_confidence_pca": ("confidence", "pca"),
}
MLP_EXTRA = {
    "global_embedding": ("embedding",),
    "conditional_embedding": ("embedding",),
    "max_confidence_embedding": ("confidence", "embedding"),
}
MLP_GRID = {
    "mlp64": ((64,), .001),
    "mlp128_32": ((128, 32), .001),
    "mlp128_64": ((128, 64), .01),
}
SVM_GRID = {"svm1": 1., "svm10": 10.}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, df):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def corrected_mapping(df):
    d = df.sort_values("index").reset_index(drop=True).copy()
    assert list(d.columns) == ["index", "feature", "family"]
    assert np.array_equal(d["index"], np.arange(561))
    assert d["family"].value_counts().to_dict() == {
        "accelerometer": 345, "gyroscope": 213, "other": 3
    }
    names = d.feature.astype(str)
    assert all("angle" in names[i] and "gravity" in names[i].lower()
               for i in range(554, 561))
    assert all("Gyro" in names[i] for i in (556, 557))
    assert all("Acc" in names[i] for i in (554, 555))
    assert [names[i] for i in (558, 559, 560)] == [
        "angle(X,gravityMean)", "angle(Y,gravityMean)", "angle(Z,gravityMean)"
    ]
    d["dependency"] = d["family"]
    d.loc[d["index"].isin([556, 557]), "dependency"] = "both"
    d.loc[d["index"].isin([558, 559, 560]), "dependency"] = "accelerometer"
    assert d.dependency.value_counts().to_dict() == {
        "accelerometer": 348, "gyroscope": 211, "both": 2
    }
    masks = {
        "full": np.arange(561),
        "accel": np.flatnonzero(d.dependency == "accelerometer"),
        "gyro": np.flatnonzero(d.dependency == "gyroscope"),
    }
    assert not np.intersect1d(masks["accel"], masks["gyro"]).size
    return d, masks


def raw_root():
    for p in (ROOT.parent / "part_a_local/data/raw/HAPT",
              ROOT / "data/raw/HAPT", ROOT.parent / "final_project/data/raw/HAPT"):
        if (p / "Train/X_train.txt").is_file():
            return p
    raise FileNotFoundError("HAPT not found at the established local dataset paths")


def load_split(raw, split):
    sub = raw / split.capitalize()
    x = np.loadtxt(sub / f"X_{split}.txt", ndmin=2)
    y = np.loadtxt(sub / f"y_{split}.txt", dtype=int, ndmin=1)
    s = np.loadtxt(sub / f"subject_id_{split}.txt", dtype=int, ndmin=1)
    n, nsub = (7767, 21) if split == "train" else (3162, 9)
    assert x.shape == (n, 561) and y.shape == s.shape == (n,)
    assert tuple(np.unique(y)) == CLASSES and len(np.unique(s)) == nsub
    assert np.isfinite(x).all()
    return x, y, s


def registration(raw, mapping):
    frozen = json.loads((E13 / "freeze.json").read_text())
    assert sha(EXT / "src/e13_nonlinear.py") == frozen["source_sha"]
    assert set(frozen["models"]) == {f"unknown_{u:02d}.joblib" for u in CLASSES}
    configs, lr_hashes = {}, {}
    for u in CLASSES:
        name = f"unknown_{u:02d}.joblib"
        assert sha(E13 / name) == frozen["models"][name], name
        model = joblib.load(E13 / name)
        assert model["u"] == u
        mlp, svm = model["selected"]["mlp"], model["selected"]["svm"]
        assert mlp in MLP_GRID and svm in SVM_GRID
        lrfile = A / f"unknown_{u:02d}_final.joblib"
        lr_hashes[lrfile.name] = sha(lrfile)
        lr = joblib.load(lrfile)["lr"].named_steps["logisticregression"]
        configs[str(u)] = {"lr_C": float(lr.C), "mlp": mlp, "svm": svm}
    return {
        "experiment": "matched sensor experts; fixed known-availability routing",
        "source_sha256": sha(Path(__file__)),
        "e13_freeze_sha256": sha(E13 / "freeze.json"),
        "lr_source_models_sha256": lr_hashes,
        "mapping_sha256": sha(MAPPING),
        "train_sha256": {f: sha(raw / "Train" / f) for f in
                         ("X_train.txt", "y_train.txt", "subject_id_train.txt")},
        "configurations": configs,
        "counts": {str(k): int(v) for k, v in mapping.dependency.value_counts().items()},
        "seed": SEED, "folds": 3, "targets": list(TARGETS), "shrinkage": SHRINK,
        "scenarios": {k: list(v) for k, v in SCENARIOS.items()},
        "detectors": {k: list(v) for k, v in {**DETECTORS, **MLP_EXTRA}.items()},
        "note": "E13 selected MLP/SVM hyperparameters and original LR C fixed per LOCO. "
                "Same hyperparameters and grouped folds in each feature mode. "
                "All scalers and geometric references fit on known fit rows only. "
                "Official Test previously examined; comparison is exploratory.",
    }


def fit_geometry(z, y):
    labels = np.unique(y)
    centers = np.stack([z[y == c].mean(0) for c in labels])
    residual = z - centers[np.searchsorted(labels, y)]
    cov = LedoitWolf(assume_centered=True).fit(residual).covariance_
    # Numerical ridge only; fixed tiny relative stabilizer.
    cov += np.eye(cov.shape[0]) * max(float(np.trace(cov) / len(cov)), 1.) * 1e-10
    L = cholesky(cov, lower=True, check_finite=False)
    whitened = solve_triangular(L, centers.T, lower=True, check_finite=False).T
    return L, whitened


def geometry_score(geo, z):
    L, centers = geo
    w = solve_triangular(L, z.T, lower=True, check_finite=False).T
    return cdist(w, centers, metric="euclidean").min(axis=1)


def embedding(model, z):
    for w, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        z = np.maximum(z @ w + b, 0.)
    return z


def fit_bundle(x, y, config):
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    widths, alpha = MLP_GRID[config["mlp"]]
    models = {
        "lr": LogisticRegression(C=config["lr_C"], solver="lbfgs",
                                 max_iter=2000, random_state=SEED),
        "mlp": MLPClassifier(hidden_layer_sizes=widths, alpha=alpha,
                             max_iter=350, random_state=SEED, early_stopping=False),
        "svm": SVC(C=SVM_GRID[config["svm"]], gamma="scale", probability=False,
                   decision_function_shape="ovr", random_state=SEED),
    }
    for model in models.values():
        model.fit(z, y)
        assert np.array_equal(model.classes_, np.unique(y))
    pca = PCA(n_components=min(128, z.shape[1], len(z)-1),
              svd_solver="randomized", random_state=SEED)
    pg = fit_geometry(pca.fit_transform(z), y)
    h = embedding(models["mlp"], z)
    es = StandardScaler().fit(h)
    eg = fit_geometry(es.transform(h), y)
    return {"scaler": scaler, "models": models, "pca": pca, "pg": pg,
            "embedding_scaler": es, "eg": eg}


def score_bundle(bundle, x):
    z = bundle["scaler"].transform(x)
    pca = geometry_score(bundle["pg"], bundle["pca"].transform(z))
    result = {}
    for family, model in bundle["models"].items():
        if family == "svm":
            p = model.predict(z)
            d = np.sort(model.decision_function(z), axis=1)
            confidence = -(d[:, -1] - d[:, -2])
        else:
            prob = model.predict_proba(z)
            p = model.classes_[prob.argmax(axis=1)]
            confidence = -np.sum(prob * np.log(np.clip(prob, 1e-15, 1)), axis=1)
        scores = {"confidence": confidence, "pca": pca}
        if family == "mlp":
            h = bundle["embedding_scaler"].transform(embedding(model, z))
            scores["embedding"] = geometry_score(bundle["eg"], h)
        assert all(np.isfinite(v).all() for v in scores.values())
        result[family] = {"pred": p, "scores": scores}
    return result


def available_query(bundle, x, fitted, available, masks):
    if fitted != "full":
        assert fitted == available
        return x[:, masks[available]]
    if available == "full":
        return x
    # Replace unavailable features by the fit-only mean, including both-sensor
    # features. A missing sensor's dependent features are never read.
    query = np.broadcast_to(bundle["scaler"].mean_, x.shape).copy()
    query[:, masks[available]] = x[:, masks[available]]
    return query


def place(bank, idx, result, n):
    for family, d in result.items():
        entry = bank.setdefault(family, {
            "pred": np.zeros(n, dtype=int),
            "scores": {k: np.full(n, np.nan) for k in d["scores"]},
        })
        entry["pred"][idx] = d["pred"]
        for k, v in d["scores"].items():
            entry["scores"][k][idx] = v


def develop_one(x, y, s, u, config, masks, reg_hash):
    keep = np.flatnonzero(y != u)
    xx, yy, ss = x[keep], y[keep], s[keep]
    labels = np.unique(yy)
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(xx, yy, ss))
    covered = np.zeros(len(yy), int)
    banks = {k: {} for k in MAP_BANKS}
    audit = []
    for fold, (tr, va) in enumerate(folds, 1):
        assert not np.intersect1d(ss[tr], ss[va]).size
        assert np.array_equal(np.unique(yy[tr]), labels)
        covered[va] += 1
        for mode in MODES:
            bundle = fit_bundle(xx[tr][:, masks[mode]], yy[tr], config)
            for key, (fitted, available) in MAP_BANKS.items():
                if fitted != mode:
                    continue
                query = available_query(bundle, xx[va], fitted, available, masks)
                place(banks[key], va, score_bundle(bundle, query), len(yy))
            audit.append({
                "unknown_class": u, "fold": fold, "mode": mode,
                "fit_rows": len(tr), "validation_rows": len(va),
                "fit_subjects": ",".join(map(str, sorted(np.unique(ss[tr])))),
                "validation_subjects": ",".join(map(str, sorted(np.unique(ss[va])))),
                "withheld_in_fit": int((yy[tr] == u).sum()),
                "feature_count": len(masks[mode]),
            })
        print(f"    fold {fold}/3 complete", flush=True)
    assert np.all(covered == 1)
    development = []
    for key, bank in banks.items():
        for family, d in bank.items():
            assert np.isin(d["pred"], labels).all()
            assert all(np.isfinite(a).all() for a in d["scores"].values())
            development.append({
                "unknown_class": u, "bank": key, "classifier": family,
                "known_closed_accuracy": float((d["pred"] == yy).mean()),
                "known_closed_macro_f1": float(f1_score(yy, d["pred"], labels=labels,
                                                       average="macro", zero_division=0)),
            })
    bundles = {mode: fit_bundle(xx[:, masks[mode]], yy, config) for mode in MODES}
    return {"unknown_class": u, "registration_sha256": reg_hash,
            "known_rows": keep, "known_y": yy, "known_subjects": ss,
            "config": config, "banks": banks, "bundles": bundles,
            "audit": audit, "development": development}


def verify_bank_checkpoint(b, u, reg_hash, y, s):
    assert b["unknown_class"] == u and b["registration_sha256"] == reg_hash
    keep = np.flatnonzero(y != u)
    assert np.array_equal(b["known_rows"], keep)
    assert np.array_equal(b["known_y"], y[keep])
    assert np.array_equal(b["known_subjects"], s[keep])
    assert set(b["banks"]) == set(MAP_BANKS)


def develop(raw, mapping, masks, reg, only):
    OUT.mkdir(parents=True, exist_ok=True)
    regfile = OUT / "registration.json"
    if regfile.exists():
        assert json.loads(regfile.read_text()) == reg, "Registration changed; preserve results"
    else:
        assert not any(OUT.iterdir()), "E15 output directory not empty"
        write_json(regfile, reg)
        write_csv(OUT / "feature_dependency_mapping.csv", mapping)
    reg_hash = sha(regfile)
    cache = OUT / "model_cache"
    cache.mkdir(exist_ok=True)
    x, y, s = load_split(raw, "train")
    for u in only:
        dest = cache / f"unknown_{u:02d}.joblib"
        if dest.exists():
            b = joblib.load(dest)
            verify_bank_checkpoint(b, u, reg_hash, y, s)
            print(f"  LOCO {u:02d} valid checkpoint reused", flush=True)
            del b
            continue
        begin = time.perf_counter()
        print(f"DEVELOP LOCO {u:02d}: {reg['configurations'][str(u)]}", flush=True)
        b = develop_one(x, y, s, u, reg["configurations"][str(u)], masks, reg_hash)
        tmp = dest.with_suffix(".joblib.tmp")
        joblib.dump(b, tmp, compress=3)
        tmp.replace(dest)
        del b
        print(f"  checkpoint saved in {time.perf_counter()-begin:.1f}s", flush=True)
    paths = [cache / f"unknown_{u:02d}.joblib" for u in CLASSES]
    print(f"Development checkpoints: {sum(p.exists() for p in paths)}/12")
    if not all(p.exists() for p in paths):
        print("E15 DEVELOPMENT CHECKPOINT: COMPLETE")
        return
    if (OUT / "freeze.json").exists():
        print("E15 freeze already exists; no overwrite")
        return
    audit, dev, digests = [], [], {}
    for u, path in zip(CLASSES, paths):
        b = joblib.load(path)
        verify_bank_checkpoint(b, u, reg_hash, y, s)
        audit.extend(b["audit"])
        dev.extend(b["development"])
        digests[path.name] = sha(path)
        del b
    assert len(audit) == 12*3*3 and len(dev) == 12*5*3
    write_csv(OUT / "split_audit.csv", pd.DataFrame(audit))
    df = pd.DataFrame(dev)
    write_csv(OUT / "development_loco_metrics.csv", df)
    summary = df.groupby(["bank", "classifier"], as_index=False)[
        ["known_closed_accuracy", "known_closed_macro_f1"]].mean()
    write_csv(OUT / "development_summary.csv", summary)
    write_json(OUT / "freeze.json", {
        "registration_sha256": reg_hash, "models_sha256": digests,
        "development_summary_sha256": sha(OUT / "development_summary.csv"),
        "feature_mapping_sha256": sha(OUT / "feature_dependency_mapping.csv"),
    })
    print(summary.round(4).to_string(index=False))
    print("E15 DEVELOPMENT FREEZE: PASS")


def rank(ref, x):
    return np.searchsorted(np.sort(ref), x, side="right") / len(ref)


def conditional(o, t, op, tp):
    a, b = rank(o, o), rank(o, t)
    for c in np.unique(op):
        v = o[op == c]
        weight = len(v) / (len(v) + SHRINK)
        a[op == c] = (1-weight)*a[op == c] + weight*rank(v, v)
        b[tp == c] = (1-weight)*b[tp == c] + weight*rank(v, t[tp == c])
    return a, b


def detector_scores(o, t, family):
    methods = {**DETECTORS, **(MLP_EXTRA if family == "mlp" else {})}
    ranks = {key: conditional(o["scores"][key], t["scores"][key], o["pred"], t["pred"])
             for key in o["scores"]}
    for name, keys in methods.items():
        if name.startswith("global"):
            k = keys[0]
            yield name, o["scores"][k], t["scores"][k]
        elif len(keys) == 1:
            yield name, *ranks[keys[0]]
        else:
            a, b = ranks[keys[0]]
            c, d = ranks[keys[1]]
            yield name, np.maximum(a, c), np.maximum(b, d)


def metrics(y, p, reject, score, u):
    known = y != u
    labels = np.unique(y[known])
    truth = np.where(known, y, 0)
    prediction = np.where(reject, 0, p)
    return {
        "known_acceptance": float((~reject[known]).mean()),
        "known_macro_acceptance": float(np.mean([(~reject[y == c]).mean() for c in labels])),
        "unknown_recall": float(reject[~known].mean()),
        "closed_known_accuracy": float((p[known] == y[known]).mean()),
        "known_macro_f1": float(f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)),
        "open_macro_f1": float(f1_score(truth, prediction, labels=np.r_[0, labels],
                                        average="macro", zero_division=0)),
        "auroc": float(roc_auc_score(~known, score)),
    }


def evaluate_one(b, xt, yt, u, masks):
    banks = {}
    for key, (mode, available) in MAP_BANKS.items():
        bundle = b["bundles"][mode]
        query = available_query(bundle, xt, mode, available, masks)
        banks[key] = score_bundle(bundle, query)
    rows = []
    for scenario, (calkey, testkey) in SCENARIOS.items():
        for family in FAMILIES:
            o, t = b["banks"][calkey][family], banks[testkey][family]
            for name, cal, score in detector_scores(o, t, family):
                assert np.isfinite(cal).all() and np.isfinite(score).all()
                for target in TARGETS:
                    threshold = float(np.quantile(cal, target))
                    reject = score > threshold
                    rows.append({
                        "unknown_class": u, "scenario": scenario, "classifier": family,
                        "detector": name, "target": target, "threshold": threshold,
                        "oof_acceptance": float((cal <= threshold).mean()),
                        **metrics(yt, t["pred"], reject, score, u),
                    })
    df = pd.DataFrame(rows)
    assert len(df) == 7 * 18 * 3
    assert not df.duplicated(["unknown_class", "scenario", "classifier", "detector", "target"]).any()
    return df


def test(raw, masks, reg):
    regfile = OUT / "registration.json"
    assert json.loads(regfile.read_text()) == reg, "Registration changed"
    frozen = json.loads((OUT / "freeze.json").read_text())
    assert frozen["registration_sha256"] == sha(regfile)
    assert frozen["development_summary_sha256"] == sha(OUT / "development_summary.csv")
    assert frozen["feature_mapping_sha256"] == sha(OUT / "feature_dependency_mapping.csv")
    cache = OUT / "model_cache"
    assert set(frozen["models_sha256"]) == {f"unknown_{u:02d}.joblib" for u in CLASSES}
    for name, digest in frozen["models_sha256"].items():
        assert sha(cache / name) == digest, name
    assert not (OUT / "test_summary.csv").exists(), "Test already completed"
    _, y, s = load_split(raw, "train")
    xt, yt, st = load_split(raw, "test")
    assert not np.intersect1d(s, st).size
    results = []
    for u in CLASSES:
        b = joblib.load(cache / f"unknown_{u:02d}.joblib")
        verify_bank_checkpoint(b, u, frozen["registration_sha256"], y, s)
        df = evaluate_one(b, xt, yt, u, masks)
        results.append(df)
        del b
        print(f"TEST LOCO {u:02d}: {len(df)} rows PASS", flush=True)
    df = pd.concat(results, ignore_index=True)
    assert len(df) == 4536
    write_csv(OUT / "test_loco_metrics.csv", df)
    fields = ["known_acceptance", "known_macro_acceptance", "unknown_recall",
              "closed_known_accuracy", "known_macro_f1", "open_macro_f1", "auroc",
              "oof_acceptance"]
    keys = ["scenario", "classifier", "detector", "target"]
    summary = df.groupby(keys, as_index=False)[fields].mean()
    write_csv(OUT / "test_summary.csv", summary)
    # Compare like-for-like methods, not best-of-Test selection.
    primary = summary[np.isclose(summary.target, .95)]
    deltas = []
    for avail in ("accel", "gyro"):
        a = primary[primary.scenario == f"{avail}_only_frozen"].set_index(["classifier", "detector"])
        for comparison in ("recalibrated", "expert"):
            c = primary[primary.scenario == f"{avail}_only_{comparison}"].set_index(["classifier", "detector"])
            assert a.index.equals(c.index)
            delta = (c[fields] - a[fields]).reset_index()
            delta["available_sensor"] = avail
            delta["comparison"] = comparison + "_minus_frozen"
            deltas.append(delta)
    write_csv(OUT / "matched_sensor_deltas_95.csv", pd.concat(deltas, ignore_index=True))
    keep = primary.detector.isin(["conditional_confidence", "conditional_pca", "max_confidence_pca",
                                  "max_confidence_embedding"])
    print("\nE15 PRIMARY COMPARISON (fixed methods, 95% target)")
    print(primary[keep][keys + fields[:6]].round(4).to_string(index=False))
    print("\nE15 TEST COVERAGE: 4536/4536 PASS")
    print("E15 COMPLETE")


def self_test():
    # Exercise every scenario and detector on grouped synthetic data.
    rng = np.random.default_rng(SEED)
    y = np.tile(np.arange(1, 5), 30)
    s = np.repeat(np.arange(30), 4)
    x = rng.normal(size=(len(y), 18)) + y[:, None] * rng.normal(size=18)
    masks = {"full": np.arange(18), "accel": np.arange(10), "gyro": np.arange(10, 16)}
    cfg = {"lr_C": .1, "mlp": "mlp64", "svm": "svm1"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = develop_one(x, y, s, 4, cfg, masks, "synthetic")
    xt = x.copy()
    d = evaluate_one(b, xt, y, 4, masks)
    assert len(d) == 378 and np.isfinite(d.select_dtypes("number").to_numpy()).all()
    full = b["bundles"]["full"]
    for avail in ("accel", "gyro"):
        q = available_query(full, xt, "full", avail, masks)
        missing = np.setdiff1d(masks["full"], masks[avail])
        assert np.array_equal(q[:, masks[avail]], xt[:, masks[avail]])
        assert np.allclose(q[:, missing], full["scaler"].mean_[missing])
        modified = xt.copy()
        modified[:, missing] += 1e6
        assert np.array_equal(q, available_query(full, modified, "full", avail, masks))
        expert = b["bundles"][avail]
        assert np.array_equal(available_query(expert, xt, avail, avail, masks),
                              available_query(expert, modified, avail, avail, masks))
    print("E15 SYNTHETIC SELF-TEST: PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, choices=["self-test", "develop", "test"])
    ap.add_argument("--only", type=int, nargs="+", choices=CLASSES, default=list(CLASSES))
    args = ap.parse_args()
    if args.phase == "self-test":
        self_test()
        return
    assert (ROOT / ".git").exists(), "Run from repository root"
    raw = raw_root()
    mapping, masks = corrected_mapping(pd.read_csv(MAPPING))
    print("Corrected feature dependencies:", mapping.dependency.value_counts().to_dict())
    reg = registration(raw, mapping)
    if args.phase == "develop":
        develop(raw, mapping, masks, reg, args.only)
    else:
        assert args.only == list(CLASSES), "Official test evaluates all twelve LOCO configurations"
        test(raw, masks, reg)


if __name__ == "__main__":
    main()
