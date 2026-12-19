import time
import numpy as np
import pandas as pd
import e12_cascaded_recognition as e

out = e.OUT
chosen = e.verify_freeze(out)

dest = out / "timing_family_batched.csv"
summary_dest = out / "timing_family_summary.csv"

assert not dest.exists()
assert not summary_dest.exists()

raw = e.e10.raw_root()
x, y, s = e.e10.load_split(raw, "train")
xt, yt, st = e.e10.load_split(raw, "test")

assert not np.intersect1d(s, st).size

rank8 = e.e8_rank_factory()

ns = e.e10.get_b_functions(
    e.e10.git_file(e.e10.NOTEBOOK)
)

settings = e.e10.read_settings(
    e.e10.git_file(e.e10.SETTINGS_FILE)
)

families = list(e.FAMILIES)

controls = [
    "always_entropy_rank_knn_rank_max",
    "always_entropy_rank_pca_rank_max",
    "always_knn_rank_pca_rank_max",
]

jobs = [
    (family, execution)
    for family in families
    for execution in ["lazy", "eager"]
] + [
    (control, "always")
    for control in controls
]

rows = []
rng = np.random.default_rng(42)

for u in e.CLASSES:
    print(f"\nTiming LOCO {u:02d}", flush=True)

    op, tp, raw_o, raw_expected, _ = (
        e.e10.outer_scores(u, x, y, s, xt, yt, st)
    )

    scaler, classify, knn, pca, full = (
        e.final_score_functions(
            u, x, y, s, ns, settings
        )
    )

    pred, raw_clean = full(xt)

    np.testing.assert_array_equal(pred, tp)

    for key in e.RAW_KEYS:
        np.testing.assert_allclose(
            raw_clean[key],
            raw_expected[key],
            atol=1e-4,
            rtol=0,
        )

    cal, q = e.banks(
        raw_o, op, raw_clean, pred, rank8
    )

    choices = e.eval_choices(chosen, u)

    policies = {
        label: e.calibrate(
            e.SPECS[choices[label]],
            cal,
            e.PRIMARY,
        )
        for label in families + controls
    }

    expected = {
        label: e.apply_rule(
            e.SPECS[choices[label]],
            policies[label],
            q,
        )
        for label in families + controls
    }

    def evaluate(label, execution):
        rule = e.SPECS[choices[label]]
        policy = policies[label]

        if rule["kind"] == "cascade":
            return e.timed_cascade(
                rule, policy, xt,
                raw_o, op, rank8,
                classify, knn, pca,
                execution == "lazy",
            )

        p, initial = classify(xt)

        def score(stage):
            key = e.raw_name(stage)

            if key == "entropy":
                values = initial[key]
            elif key == "knn":
                values = knn(xt)
            else:
                values = pca(xt)

            return e.rank_one(
                stage, raw_o, op,
                values, p, rank8,
            )

        a = score(rule["first"])
        b = score(rule["second"])

        reject = np.maximum(a, b) > policy["t"]

        return p, reject, np.ones(len(xt), bool)

    def verify(label, output):
        p, reject, route = output

        np.testing.assert_array_equal(p, pred)
        np.testing.assert_array_equal(
            reject, expected[label][0]
        )
        np.testing.assert_array_equal(
            route, expected[label][1]
        )

    # Warm up each execution path.
    for label, execution in jobs:
        verify(label, evaluate(label, execution))

    # Randomized execution order reduces timing bias.
    for repeat in range(3):
        for idx in rng.permutation(len(jobs)):
            label, execution = jobs[idx]

            t0 = time.perf_counter()

            output = evaluate(label, execution)

            elapsed = time.perf_counter() - t0

            verify(label, output)

            rows.append({
                "unknown_class": u,
                "detector": label,
                "candidate": choices[label],
                "execution": execution,
                "repeat": repeat + 1,
                "seconds": elapsed,
                "windows": len(xt),
                "secondary_scored": (
                    int(output[2].sum())
                    if execution == "lazy"
                    else len(xt)
                ),
            })

    print("  All decision parity checks: PASS")

df = pd.DataFrame(rows)

assert len(df) == 12 * len(jobs) * 3

e.atomic_csv(dest, df)

per_loco = df.groupby(
    ["detector", "execution", "unknown_class"],
    as_index=False,
)[["seconds", "secondary_scored", "windows"]].median()

summary = per_loco.groupby(
    ["detector", "execution"],
    as_index=False,
)[["seconds", "secondary_scored", "windows"]].mean()

summary["windows_per_second"] = (
    summary["windows"] / summary["seconds"]
)

e.atomic_csv(summary_dest, summary)

print("\nFAMILY TIMING SUMMARY")
print(summary.round(4).to_string(index=False))

times = summary.pivot(
    index="detector",
    columns="execution",
    values="seconds",
).dropna(subset=["lazy", "eager"])

times["speedup"] = times["eager"] / times["lazy"]

times["time_reduction_pct"] = (
    100 * (1 - times["lazy"] / times["eager"])
)

print("\nCASCADE SPEEDUPS")
print(times.round(4).to_string())

print("\nE12 FAMILY TIMING: COMPLETE")
