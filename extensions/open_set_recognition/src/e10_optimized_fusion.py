#!/usr/bin/env python3
"""E10: select novelty fusion on training-subject proxy activities, then freeze/test.

Run from the project root. Writes only a new extension result directory.
The two phases must be executed separately; no official test is read in develop.
"""
import argparse
import ast
import hashlib
import io
import json
import subprocess
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
A = EXT / "results/02_alternative_novelty_scores/model_cache"
B = ROOT / "results/pooled_knn_lr"
G = EXT / "results/09_robust_geometry/score_cache"
BASE = "e6063df"
NOTEBOOK = "src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb"
SETTINGS_FILE = "results/pooled_knn_lr/gate_selected_configs.csv"
CLASSES = tuple(range(1, 13))
SEED = 42
TARGETS = (0.90, 0.95, 0.98)
PRIMARY = 0.95
PROXY_C = 0.1
SUPPORT = 30
SHRINKAGE = 100
COMPONENTS = ("msp", "entropy", "knn", "pca_128", "pca_256", "ridge_add_0.50")
METRICS = ("known_acceptance", "known_macro_acceptance", "unknown_recall",
           "known_macro_f1", "open_macro_f1", "auroc")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(Path(path).read_bytes())


def git_file(path):
    return subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def raw_root():
    candidates = (ROOT.parent / "part_a_local/data/raw/HAPT",
                  ROOT / "data/raw/HAPT",
                  ROOT.parent / "final_project/data/raw/HAPT")
    for p in candidates:
        if (p / "Train/X_train.txt").is_file():
            return p
    raise FileNotFoundError(f"No HAPT dataset found in {candidates}")


def load_split(raw, split):
    p = raw / split.capitalize()
    x = np.loadtxt(p / f"X_{split}.txt", ndmin=2)
    y = np.loadtxt(p / f"y_{split}.txt", dtype=int, ndmin=1)
    s = np.loadtxt(p / f"subject_id_{split}.txt", dtype=int, ndmin=1)
    assert x.shape == ((7767 if split == "train" else 3162), 561)
    assert y.shape == s.shape == (len(x),)
    assert tuple(np.unique(y)) == CLASSES
    assert len(np.unique(s)) == (21 if split == "train" else 9)
    assert np.isfinite(x).all()
    return x, y, s


def get_b_functions(notebook_bytes):
    """Extract only original pure function definitions, never execute notebook cells."""
    names = {
        "regularized_cholesky", "whiten", "fitted_discriminant",
        "_coordinates", "_index", "fit_lda_reference", "pooled_score",
        "reference_features", "fit_reference", "query", "needs_pca",
        "score_gate_features", "proxy_activity_pairs", "proxy_subject_folds"
    }
    ns = {
        "np": np, "cholesky": cholesky, "solve_triangular": solve_triangular,
        "PCA": PCA, "StandardScaler": StandardScaler,
        "euclidean_distances": euclidean_distances,
        "NearestNeighbors": NearestNeighbors,
        "StratifiedGroupKFold": StratifiedGroupKFold,
        "EPSILON": 1e-8, "POOL_K": (3, 9, 21, 35),
        "RANDOM_STATE": SEED, "CLASS_IDS": CLASSES,
    }
    defs = {}
    for cell in json.loads(notebook_bytes)["cells"]:
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        # Some unrelevant cells may contain notebook syntax. Only inspect
        # cells that can contain one of the requested definitions.
        if not any(f"def {n}(" in source for n in names):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                assert node.name not in defs, node.name
                defs[node.name] = node
    assert set(defs) == names, names - set(defs)
    module = ast.fix_missing_locations(ast.Module(body=list(defs.values()), type_ignores=[]))
    exec(compile(module, NOTEBOOK, "exec"), ns)
    return ns


def read_settings(csv_bytes):
    f = pd.read_csv(io.BytesIO(csv_bytes))
    assert sorted(f.unknown_class_id.tolist()) == list(CLASSES)
    out = {}
    for _, r in f.iterrows():
        out[int(r.unknown_class_id)] = dict(
            auxiliary=str(r.auxiliary), auxiliary_weight=float(r.auxiliary_weight),
            rescue_strength=float(r.rescue_strength), support_cutoff=float(r.support_cutoff),
            neighbor_agreement=str(r.neighbor_agreement).lower() == "true",
            k=int(r.k), aggregation=str(r.aggregation))
    return out


def whitened_distance(z, centers, cov):
    factor = cholesky(cov, lower=True)
    zw = solve_triangular(factor, z.T, lower=True, check_finite=False).T
    cw = solve_triangular(factor, centers.T, lower=True, check_finite=False).T
    return cdist(zw, cw, metric="euclidean").min(axis=1)


def residual_cov(z, labels):
    classes, inverse = np.unique(labels, return_inverse=True)
    centers = np.stack([z[labels == c].mean(axis=0) for c in classes])
    cov = LedoitWolf(assume_centered=True).fit(z - centers[inverse]).covariance_
    return centers, cov


def geometry(x, y, q):
    """E10 geometry definition, shared verbatim by proxy and final scoring."""
    scaler = StandardScaler().fit(x)
    z, v = scaler.transform(x), scaler.transform(q)
    pca = PCA(n_components=256, svd_solver="full").fit(z)
    zp, vp = pca.transform(z), pca.transform(v)
    result = {}
    for d in (128, 256):
        centers, cov = residual_cov(zp[:, :d], y)
        result[f"pca_{d}"] = whitened_distance(vp[:, :d], centers, cov)
    centers, cov = residual_cov(z, y)
    # Explicit additive ridge; do not assume E9 used the identical formula.
    regularized = cov + 0.50 * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    result["ridge_add_0.50"] = whitened_distance(v, centers, regularized)
    assert all(np.isfinite(a).all() for a in result.values())
    return result


def lr_scores(x, y, q):
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=PROXY_C, solver="lbfgs", max_iter=2000,
                            random_state=SEED).fit(scaler.transform(x), y)
    if np.any(lr.n_iter_ >= lr.max_iter):
        raise RuntimeError("Proxy logistic regression did not converge")
    p = lr.predict_proba(scaler.transform(q))
    pred = lr.classes_[p.argmax(axis=1)]
    return pred, {"msp": 1 - p.max(axis=1),
                  "entropy": -np.sum(p * np.log(np.clip(p, 1e-15, 1)), axis=1)}


def percentile(reference, values):
    assert len(reference) and np.isfinite(reference).all()
    assert np.isfinite(values).all()
    return np.searchsorted(np.sort(reference), values, side="right") / len(reference)


def class_rank(reference, ref_pred, values, pred):
    result = percentile(reference, values)
    for cls in np.unique(pred):
        bank = reference[ref_pred == cls]
        mask = pred == cls
        if len(bank) >= SUPPORT:
            w = len(bank) / (len(bank) + SHRINKAGE)
            result[mask] = (1 - w) * result[mask] + w * percentile(bank, values[mask])
    return result


def candidate_specs():
    specs = {}
    for c in COMPONENTS:
        specs[c + "_raw"] = {"components": [c], "rank": "raw", "combine": "mean"}
        specs[c + "_conditional"] = {"components": [c], "rank": "conditional", "combine": "mean"}
    pairs = [("entropy", "knn")]
    for g in ("pca_128", "pca_256", "ridge_add_0.50"):
        pairs.extend([("entropy", g), ("knn", g)])
    triples = [("entropy", "knn", g) for g in ("pca_128", "pca_256", "ridge_add_0.50")]
    for combo in pairs + triples:
        for rank in ("global", "conditional"):
            for op in (("mean", "max") if len(combo) == 2 else ("mean", "max", "median", "knn_weighted")):
                spec = {"components": list(combo), "rank": rank, "combine": op}
                if op == "knn_weighted":
                    spec["weights"] = [.25, .50, .25]
                specs["+".join(combo) + "_" + rank + "_" + op] = spec
    return specs


def transformed_scores(cal, cp, query, qp, specs):
    """Reference arrays contain only known OOF rows."""
    banks = {}
    for c in COMPONENTS:
        for mode in ("raw", "global", "conditional"):
            if mode == "raw":
                a, b = cal[c], query[c]
            elif mode == "global":
                a, b = percentile(cal[c], cal[c]), percentile(cal[c], query[c])
            else:
                a = class_rank(cal[c], cp, cal[c], cp)
                b = class_rank(cal[c], cp, query[c], qp)
            banks[(c, mode)] = (a, b)
    for name, spec in specs.items():
        mode, op = spec["rank"], spec["combine"]
        a, b = (np.column_stack([banks[(c, mode)][i] for c in spec["components"]])
                for i in (0, 1))
        if op == "mean":
            yield name, a.mean(axis=1), b.mean(axis=1)
        elif op == "max":
            yield name, a.max(axis=1), b.max(axis=1)
        elif op == "median":
            yield name, np.median(a, axis=1), np.median(b, axis=1)
        else:
            yield name, np.average(a, axis=1, weights=spec["weights"]), np.average(b, axis=1, weights=spec["weights"])


def measures(y, pred, reject, score, unknown):
    is_unknown = y == unknown
    known = ~is_unknown
    classes = np.unique(y[known])
    assert is_unknown.any() and known.any()
    out = np.where(reject, 0, pred)
    truth = np.where(is_unknown, 0, y)
    return dict(
        known_acceptance=float((~reject[known]).mean()),
        known_macro_acceptance=float(np.mean([(~reject[y == c]).mean() for c in classes])),
        unknown_recall=float(reject[is_unknown].mean()),
        known_macro_f1=f1_score(y[known], out[known], labels=classes, average="macro", zero_division=0),
        open_macro_f1=f1_score(truth, out, labels=np.r_[0, classes], average="macro", zero_division=0),
        auroc=roc_auc_score(is_unknown, score),
    )


def proxy_pair(x, y, s, pair, ns, settings):
    """Fit each unordered pair once, score both pseudo-unknown directions."""
    pred = np.full(len(y), -1, dtype=int)
    folds = np.zeros(len(y), dtype=int)
    shared = {c: np.full(len(y), np.nan) for c in COMPONENTS if c != "knn"}
    knn = {u: np.full(len(y), np.nan) for u in pair}
    for fold, (tr, val_subjects, _) in enumerate(ns["proxy_subject_folds"](y, s, pair, 3, SEED), 1):
        va = np.flatnonzero(np.isin(s, val_subjects))
        assert not np.intersect1d(s[tr], s[va]).size
        assert not np.isin(y[tr], pair).any()
        assert len(np.unique(y[tr])) == 10 and not folds[va].any()
        pred[va], scores = lr_scores(x[tr], y[tr], x[va])
        scores.update(geometry(x[tr], y[tr], x[va]))
        for c, values in scores.items():
            shared[c][va] = values
        aux = any(ns["needs_pca"](settings[u]) for u in pair)
        ref = ns["fit_reference"](x[tr], y[tr], s[tr], lda_shrinkage=.05,
                                  pca_components=48, fit_auxiliary=aux)
        evidence = (ns["query"](ref, x[va]) if aux
                    else ns["reference_features"](ref, x[va]))
        for u in pair:
            knn[u][va] = ns["score_gate_features"](evidence, settings[u])
        folds[va] = fold
        print(f"    fold {fold}/3: {len(tr)} training, {len(va)} validation windows", flush=True)
    assert set(folds) == {1, 2, 3}
    assert all(np.isfinite(a).all() for a in shared.values())
    assert all(np.isfinite(a).all() for a in knn.values())
    return pred, folds, shared, knn


def proxy_metrics(y, pred, folds, scores, outer, pseudo, specs):
    # Only the pseudo-unknown is evaluated. Actual outer unknown is never used.
    use = y != outer
    pred, y, folds = pred[use], y[use], folds[use]
    scores = {c: a[use] for c, a in scores.items()}
    rejected = {name: np.zeros(len(y), dtype=bool) for name in specs}
    ranking = {name: np.full(len(y), np.nan) for name in specs}
    for f in (1, 2, 3):
        # Calibrate using known out-of-fold rows from the other two folds.
        cal = (folds != f) & (y != pseudo)
        va = folds == f
        a = {c: v[cal] for c, v in scores.items()}
        b = {c: v[va] for c, v in scores.items()}
        assert cal.any() and va.any()
        for name, o, t in transformed_scores(a, pred[cal], b, pred[va], specs):
            rejected[name][va] = t > np.quantile(o, PRIMARY)
            ranking[name][va] = percentile(o, t)
    rows = []
    for name in specs:
        rows.append(dict(outer_unknown=outer, proxy_unknown=pseudo, candidate=name,
                         **measures(y, pred, rejected[name], ranking[name], pseudo)))
    return rows


def select_rules(proxy):
    avg = proxy.groupby(["outer_unknown", "candidate"], as_index=False)[list(METRICS)].mean()
    selected = []
    for u in CLASSES:
        a = avg[avg.outer_unknown == u]
        baseline = a[a.candidate == "msp_raw"].iloc[0]
        feasible = a[(a.known_acceptance >= .94) & (a.known_macro_acceptance >= .90)]
        if len(feasible):
            balanced = feasible.sort_values(["open_macro_f1", "unknown_recall", "candidate"],
                                            ascending=[False, False, True]).iloc[0]
            reason_bal = "constraints_met"
        else:
            balanced = baseline
            reason_bal = "no_feasible_candidate_fallback_msp"
        rec = feasible[(feasible.open_macro_f1 >= baseline.open_macro_f1 - .01) &
                       (feasible.known_macro_acceptance >= baseline.known_macro_acceptance - .02)]
        if len(rec):
            recall = rec.sort_values(["unknown_recall", "open_macro_f1", "candidate"],
                                     ascending=[False, False, True]).iloc[0]
            reason_rec = "constraints_met"
        else:
            recall = baseline
            reason_rec = "no_feasible_candidate_fallback_msp"
        for obj, row, reason in [("balanced", balanced, reason_bal), ("recall", recall, reason_rec)]:
            selected.append(dict(outer_unknown=u, objective=obj, candidate=row.candidate,
                                 selection_status=reason, **{k: float(row[k]) for k in METRICS}))
    return avg, pd.DataFrame(selected)


def develop(out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty. Use a new --out directory.")
    raw = raw_root()
    notebook, config = git_file(NOTEBOOK), git_file(SETTINGS_FILE)
    ns, settings = get_b_functions(notebook), read_settings(config)
    pairs = list(ns["proxy_activity_pairs"]())
    assert len(pairs) == 24 and len(set(pairs)) == 24
    for u in CLASSES:
        assert sum(u in p for p in pairs) == 4
    specs = candidate_specs()
    metadata = dict(baseline_ref=BASE, notebook_sha256=sha(notebook), settings_sha256=sha(config),
                    script_sha256=digest(__file__), train_sha256={p.name: digest(p) for p in
                      (raw / "Train").glob("*_train.txt") if p.is_file()},
                    pair_count=len(pairs), pairs=pairs, candidates=len(specs), seed=SEED,
                    proxy_lr_C=PROXY_C, primary_target=PRIMARY, targets=TARGETS,
                    support_min=SUPPORT, shrinkage_strength=SHRINKAGE,
                    geometry="PCA full 256 then 128/256, pooled residual LedoitWolf; additive ridge 0.50 * mean diagonal",
                    calibration="proxy: known rows in other OOF folds; official: all known OOF rows",
                    balanced="maximize mean proxy open_macro_f1, known_acceptance>=.94, known_macro_acceptance>=.90",
                    recall="maximize mean proxy unknown_recall, same constraints plus F1>=MSP-.01 and macro acceptance>=MSP-.02",
                    fallback="msp_raw if no feasible candidate",
                    note="Historic component families/settings exploratory; proxy LR fixed C=.1, final LR frozen E2 per-LOCO C")
    write_json(out / "run_config.json", metadata)
    write_json(out / "candidate_specs.json", specs)
    pair_out = out / "proxy_pairs"
    pair_out.mkdir()
    x, y, s = load_split(raw, "train")
    print(f"E10 DEVELOPMENT: {len(pairs)} pairs x 3 folds, {len(specs)} candidates", flush=True)
    print("Official Test is not loaded in this phase.", flush=True)
    start = time.perf_counter()
    frames = []
    for i, pair in enumerate(pairs, 1):
        begin = time.perf_counter()
        print(f"  Pair {i:02d}/{len(pairs)}: {pair}", flush=True)
        pred, folds, scores, knn = proxy_pair(x, y, s, pair, ns, settings)
        rows = []
        for u, p in (pair, pair[::-1]):
            rows.extend(proxy_metrics(y, pred, folds, {**scores, "knn": knn[u]}, u, p, specs))
        frame = pd.DataFrame(rows)
        frame.to_csv(pair_out / f"pair_{pair[0]:02d}_{pair[1]:02d}.csv", index=False)
        frames.append(frame)
        print(f"    complete in {time.perf_counter()-begin:.1f}s", flush=True)
    proxy = pd.concat(frames, ignore_index=True)
    assert len(proxy) == 48 * len(specs)
    assert not proxy.duplicated(["outer_unknown", "proxy_unknown", "candidate"]).any()
    assert (proxy.groupby(["outer_unknown", "candidate"]).size() == 4).all()
    proxy.to_csv(out / "proxy_metrics.csv", index=False)
    avg, selected = select_rules(proxy)
    avg.to_csv(out / "proxy_summary.csv", index=False)
    selected.to_csv(out / "selected_rules.csv", index=False)
    write_json(out / "selection_freeze.json", {
        "rules_sha256": digest(out / "selected_rules.csv"),
        "specs_sha256": digest(out / "candidate_specs.json"),
        "config_sha256": digest(out / "run_config.json"),
        "proxy_metrics_sha256": digest(out / "proxy_metrics.csv"),
        "official_test_read": False,
    })
    print("\nFROZEN DEVELOPMENT CHOICES")
    print(selected[["outer_unknown", "objective", "candidate", "unknown_recall",
                    "known_macro_acceptance", "open_macro_f1", "selection_status"]].round(4).to_string(index=False))
    print(f"Development seconds: {time.perf_counter()-start:.1f}")
    print("E10 DEVELOPMENT: COMPLETE")
    print("SELECTION FREEZE: COMPLETE")


def aligned(left, right, cols):
    for col in cols:
        np.testing.assert_array_equal(left[col].to_numpy(), right[col].to_numpy(), err_msg=col)


def outer_scores(u, x, y, s, xt, yt, st):
    name = f"unknown_{u:02d}"
    ao = pd.read_csv(A / f"{name}_oof.csv").sort_values("row_index")
    at = pd.read_csv(A / f"{name}_test.csv").sort_values("test_row_index")
    bo = pd.read_csv(B / "oof" / f"{name}.csv").sort_values("row_index")
    bt = pd.read_csv(B / "predictions" / f"{name}.csv")
    bt = bt[np.isclose(bt.target_known_acceptance, PRIMARY)].sort_values("test_row_index")
    aligned(ao, bo, ["row_index", "subject_id", "true_activity_id", "fold"])
    aligned(at, bt, ["test_row_index", "subject_id", "true_activity_id"])
    known = np.flatnonzero(y != u)
    np.testing.assert_array_equal(ao.row_index, known)
    np.testing.assert_array_equal(ao.true_activity_id, y[known])
    np.testing.assert_array_equal(ao.subject_id, s[known])
    np.testing.assert_array_equal(at.test_row_index, np.arange(len(yt)))
    np.testing.assert_array_equal(at.true_activity_id, yt)
    np.testing.assert_array_equal(at.subject_id, st)
    oof_pred = ao.predicted_activity_id.to_numpy()
    test_pred = at.closed_prediction.to_numpy()
    assert not np.any(oof_pred == u) and not np.any(test_pred == u)
    # Recompute geometry so that proxy and official definitions are identical.
    # LR and kNN retain their original frozen E2 and Method B outputs.
    geometry_names = COMPONENTS[3:]
    oof_geom = {c: np.full(len(y), np.nan) for c in geometry_names}
    folder, = (ROOT / "data/preprocessed/3-fold").glob(f"LOCO{u}-*")
    for f in (1, 2, 3):
        tr = np.loadtxt(folder / f"fold_{f}/Train/row_index_train.txt", dtype=int, ndmin=1)
        va = np.loadtxt(folder / f"fold_{f}/Validation/row_index_val.txt", dtype=int, ndmin=1)
        assert not np.intersect1d(s[tr], s[va]).size
        assert not np.any(y[tr] == u) and not np.any(y[va] == u)
        np.testing.assert_array_equal(np.sort(va), ao.loc[ao.fold == f, "row_index"])
        np.testing.assert_array_equal(np.sort(np.r_[tr, va]), known)
        for c, values in geometry(x[tr], y[tr], x[va]).items():
            assert not np.isfinite(oof_geom[c][va]).any()
            oof_geom[c][va] = values
    oof_geom = {c: v[known] for c, v in oof_geom.items()}
    test_geom = geometry(x[known], y[known], xt)
    oof = {"msp": ao.msp.to_numpy(), "entropy": ao.entropy.to_numpy(),
           "knn": bo.novelty_score.to_numpy(), **oof_geom}
    test = {"msp": at.msp.to_numpy(), "entropy": at.entropy.to_numpy(),
            "knn": bt.novelty_score.to_numpy(), **test_geom}
    assert all(np.isfinite(v).all() for v in list(oof.values()) + list(test.values()))
    audit = []
    # E9 comparison is descriptive only; a mathematical mismatch is recorded,
    # not hidden by substituting a different score during official evaluation.
    for split, meta, data in (("oof", ao, oof_geom), ("test", at, test_geom)):
        path = G / f"{name}_{split}.csv"
        if path.is_file():
            key = "row_index" if split == "oof" else "test_row_index"
            g = pd.read_csv(path).sort_values(key)
            aligned(meta, g, [key, "subject_id", "true_activity_id"])
            for c in geometry_names:
                old_name = "ridge_0.50" if c == "ridge_add_0.50" else c
                if old_name in g:
                    old, new = g[old_name].to_numpy(), data[c]
                    audit.append(dict(unknown_class=u, split=split, detector=c, e9_detector=old_name,
                                      max_abs_difference=float(np.max(np.abs(old-new))),
                                      pearson=float(np.corrcoef(old, new)[0, 1])))
    return oof_pred, test_pred, oof, test, audit


def test_phase(out):
    if (out / "test_summary.csv").exists():
        raise FileExistsError("Official test already completed here; preserve existing results.")
    frozen = json.loads((out / "selection_freeze.json").read_text())
    assert frozen["official_test_read"] is False
    for file, key in (("selected_rules.csv", "rules_sha256"), ("candidate_specs.json", "specs_sha256"),
                      ("run_config.json", "config_sha256"), ("proxy_metrics.csv", "proxy_metrics_sha256")):
        assert digest(out / file) == frozen[key], f"Frozen artifact changed: {file}"
    cfg = json.loads((out / "run_config.json").read_text())
    assert cfg["script_sha256"] == digest(__file__), "Script changed after selection"
    assert cfg["notebook_sha256"] == sha(git_file(NOTEBOOK))
    assert cfg["settings_sha256"] == sha(git_file(SETTINGS_FILE))
    specs = json.loads((out / "candidate_specs.json").read_text())
    assert specs == candidate_specs()
    chosen = pd.read_csv(out / "selected_rules.csv")
    assert len(chosen) == 24 and not chosen.duplicated(["outer_unknown", "objective"]).any()
    assert set(chosen.objective) == {"balanced", "recall"}
    raw = raw_root()
    for name, h in cfg["train_sha256"].items():
        assert digest(raw / "Train" / name) == h
    x, y, s = load_split(raw, "train")
    xt, yt, st = load_split(raw, "test")  # first official test access
    assert not np.intersect1d(s, st).size
    anchors = ["msp_raw", "entropy_raw", "entropy_conditional", "knn_raw",
               "knn_conditional", "pca_128_raw", "pca_256_raw", "ridge_add_0.50_raw"]
    records, audits = [], []
    start = time.perf_counter()
    print("SELECTION FREEZE VERIFIED -- official test evaluation", flush=True)
    for u in CLASSES:
        op, tp, o, t, audit = outer_scores(u, x, y, s, xt, yt, st)
        audits.extend(audit)
        choices = {a: a for a in anchors}
        for r in chosen[chosen.outer_unknown == u].itertuples():
            choices[f"e10_{r.objective}"] = r.candidate
        needed = {k: specs[k] for k in set(choices.values())}
        score_pairs = {name: (a, b) for name, a, b in transformed_scores(o, op, t, tp, needed)}
        for label, candidate in choices.items():
            a, b = score_pairs[candidate]
            for target in TARGETS:
                threshold = float(np.quantile(a, target))
                records.append(dict(unknown_class=u, detector=label, selected_candidate=candidate,
                                    target=target, threshold=threshold,
                                    oof_known_acceptance=float((a <= threshold).mean()),
                                    **measures(yt, tp, b > threshold, b, u)))
        print(f"  LOCO {u:02d}: {choices['e10_balanced']} | {choices['e10_recall']}", flush=True)
    metrics = pd.DataFrame(records)
    assert len(metrics) == 12 * (len(anchors)+2) * len(TARGETS)
    assert not metrics.duplicated(["unknown_class", "detector", "target"]).any()
    metrics.to_csv(out / "test_loco_metrics.csv", index=False)
    if audits:
        pd.DataFrame(audits).to_csv(out / "e9_score_comparison.csv", index=False)
    summary = metrics.groupby(["detector", "target"], as_index=False)[list(METRICS)].mean()
    summary.to_csv(out / "test_summary.csv", index=False)
    print("\nE10 OFFICIAL TEST -- 95% TARGET, MACRO ACROSS 12 LOCO RUNS")
    print(summary[np.isclose(summary.target, PRIMARY)].sort_values("unknown_recall", ascending=False).round(4).to_string(index=False))
    print(f"Test seconds: {time.perf_counter()-start:.1f}")
    print("E10 TEST: COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=["develop", "test"])
    parser.add_argument("--out", type=Path, default=EXT / "results/10_optimized_fusion")
    args = parser.parse_args()
    if not (ROOT / ".git").exists():
        raise RuntimeError("Run from ECE4450J-T13-Final-Project root.")
    out = args.out.resolve()
    assert out.is_relative_to(EXT.resolve()), "Output must remain inside the extension"
    if args.phase == "develop":
        develop(out)
    else:
        test_phase(out)


if __name__ == "__main__":
    main()
