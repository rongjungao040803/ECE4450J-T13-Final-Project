from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"

methods = {
    "A": "logistic_regression",
    "B": "pooled_knn_lr",
    "C": "one_class_svm",
}

rows = []

for method, directory in methods.items():
    for unknown in range(1, 13):
        path = (
            ROOT / "results" / directory
            / "predictions"
            / f"unknown_{unknown:02d}.csv"
        )

        df = pd.read_csv(path)

        for target in [0.90, 0.95, 0.98]:
            d = df.loc[
                np.isclose(
                    df["target_known_acceptance"].fillna(-1),
                    target
                )
            ].copy()

            known = d["true_activity_id"] != unknown

            labels = sorted(
                d.loc[known, "evaluation_label"].unique()
            )

            y = d["evaluation_label"]
            p = d["predicted_label"]

            f1_all = f1_score(
                y, p,
                labels=labels,
                average="macro",
                zero_division=0
            )

            f1_known_only = f1_score(
                y[known], p[known],
                labels=labels,
                average="macro",
                zero_division=0
            )

            rows.append({
                "method": method,
                "unknown_class": unknown,
                "target": target,
                "known_f1_all_samples": f1_all,
                "known_f1_known_samples_only": f1_known_only,
                "difference": f1_known_only - f1_all,
            })

results = pd.DataFrame(rows)

summary = (
    results.groupby(["method", "target"])
    .mean(numeric_only=True)
    .drop(columns="unknown_class")
    .reset_index()
)

out = EXT / "results/00_baseline_verification"

results.to_csv(
    out / "metric_definition_audit.csv",
    index=False
)

summary.to_csv(
    out / "metric_definition_summary.csv",
    index=False
)

print(summary.round(4).to_string(index=False))
