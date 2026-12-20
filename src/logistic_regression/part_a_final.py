import csv
import json
import warnings
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "HAPT"
DEV = ROOT / "results" / "dev"
DEST = ROOT / "results" / "logistic_regression"
ACTIVITIES = tuple(range(1, 13))
TARGETS = (0.90, 0.95, 0.98)
UNKNOWN = 0

SUMMARY_FIELDS = (
    "known_acceptance_rate", "known_frr", "unknown_recall", "unknown_far",
    "known_macro_f1", "overall_open_set_macro_f1", "unknown_auroc",
    "train_time_seconds", "predict_time_seconds",
)


def load_split(kind, expected_rows, expected_subjects):
    folder = DATA / kind.capitalize()
    X = np.loadtxt(folder / f"X_{kind}.txt", ndmin=2)
    y = np.loadtxt(folder / f"y_{kind}.txt", dtype=int, ndmin=1)
    subjects = np.loadtxt(folder / f"subject_id_{kind}.txt", dtype=int, ndmin=1)
    if (
        X.shape != (expected_rows, 561)
        or y.shape != (expected_rows,)
        or subjects.shape != y.shape
        or not np.isfinite(X).all()
        or set(y) != set(ACTIVITIES)
        or len(set(subjects)) != expected_subjects
    ):
        raise ValueError(f"Unexpected data in {folder}")
    return X, y, subjects


def load_settings():
    settings = {}
    for activity in ACTIVITIES:
        path = DEV / f"unknown_{activity:02d}.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        thresholds = {
            row["target_known_acceptance"]: row["novelty_threshold"]
            for row in config["thresholds"]
        }
        if (
            config["withheld_activity_id"] != activity
            or config["validation_folds"] != 3
            or config["selected_C"] not in (0.01, 0.1, 1.0, 10.0)
            or len(config["thresholds"]) != 3
            or set(thresholds) != set(TARGETS)
            or not 0 <= thresholds[0.90] <= thresholds[0.95] <= thresholds[0.98] <= 1
        ):
            raise ValueError(f"Invalid saved settings in {path}")
        settings[activity] = config
    return settings


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(output, settings, names, X_train, y_train, X_test, y_test, test_subjects):
    pred_dir = output / "predictions"
    pred_dir.mkdir()
    metrics, per_class = [], []

    for activity, config in settings.items():
        keep = y_train != activity
        X_known, y_known = X_train[keep], y_train[keep]
        if len(y_known) != config["calibration_windows"]:
            raise ValueError(f"Training count disagrees with calibration for LOCO {activity}")

        labels = [label for label in ACTIVITIES if label != activity] + [UNKNOWN]
        truth = np.where(y_test == activity, UNKNOWN, y_test)
        known_test = truth != UNKNOWN

        start = perf_counter()
        majority = int(np.bincount(y_known).argmax())
        majority_train = perf_counter() - start
        start = perf_counter()
        majority_pred = np.full(y_test.shape, majority, dtype=int)
        majority_predict = perf_counter() - start

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=config["selected_C"], solver="lbfgs", max_iter=2000, random_state=42
            ),
        )
        start = perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(X_known, y_known)
        lr_train = perf_counter() - start

        start = perf_counter()
        probabilities = model.predict_proba(X_test)
        max_probability = probabilities.max(axis=1)
        novelty = 1.0 - max_probability
        closed_pred = model.classes_[probabilities.argmax(axis=1)]
        lr_predict = perf_counter() - start
        auroc = float(roc_auc_score(~known_test, novelty))

        variants = [
            ("majority_class", None, None, majority_pred, majority_train, majority_predict),
            ("closed_set_logistic_regression", None, None, closed_pred, lr_train, lr_predict),
        ]
        for entry in config["thresholds"]:
            target = entry["target_known_acceptance"]
            threshold = entry["novelty_threshold"]
            start = perf_counter()
            prediction = np.where(novelty > threshold, UNKNOWN, closed_pred)
            predict_time = lr_predict + (perf_counter() - start)
            variants.append(
                ("logistic_regression", target, threshold, prediction, lr_train, predict_time)
            )

        predictions = []
        for method, target, threshold, pred, train_s, predict_s in variants:
            scored = method != "majority_class"
            metadata = {
                "method": method,
                "unknown_class_id": activity,
                "unknown_class_name": names[activity],
                "target_known_acceptance": target,
            }
            precision, recall, f1, support = precision_recall_fscore_support(
                truth, pred, labels=labels, zero_division=0
            )
            known_acceptance = float((pred[known_test] != UNKNOWN).mean())
            unknown_recall = float(recall[-1])
            metrics.append({
                **metadata,
                "known_acceptance_rate": known_acceptance,
                "known_frr": 1.0 - known_acceptance,
                "unknown_recall": unknown_recall,
                "unknown_far": 1.0 - unknown_recall,
                "known_macro_f1": float(f1[:-1].mean()),
                "overall_open_set_macro_f1": float(f1.mean()),
                "unknown_auroc": auroc if scored else None,
                "train_time_seconds": train_s,
                "predict_time_seconds": predict_s,
                "random_seed": 42,
            })
            for i, label in enumerate(labels):
                per_class.append({
                    **metadata,
                    "evaluation_label_id": label,
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                })

            for i, (subject, original, actual, predicted) in enumerate(
                zip(test_subjects, y_test, truth, pred)
            ):
                predictions.append({
                    **metadata,
                    "test_row_index": i,
                    "subject_id": int(subject),
                    "true_activity_id": int(original),
                    "true_activity_name": names[original],
                    "evaluation_label": names[actual],
                    "predicted_label": names[predicted],
                    "evaluation_label_id": int(actual),
                    "predicted_label_id": int(predicted),
                    "max_probability": float(max_probability[i]) if scored else None,
                    "novelty_score": float(novelty[i]) if scored else None,
                    "rejection_threshold": threshold,
                    "was_rejected": int(predicted == UNKNOWN),
                })

            if target == 0.95:
                print(
                    f"LOCO {activity:02d} {names[activity]:<20} "
                    f"known acceptance={known_acceptance:.2%}  "
                    f"unknown recall={unknown_recall:.2%}",
                    flush=True,
                )

        if len(predictions) != 5 * len(y_test):
            raise RuntimeError(f"Incomplete predictions for LOCO {activity}")
        write_csv(pred_dir / f"unknown_{activity:02d}.csv", predictions)

    if len(metrics) != 60 or len(per_class) != 720:
        raise RuntimeError("Expected 60 run-level rows and 720 class-level rows")
    write_csv(output / "loco_metrics.csv", metrics)
    write_csv(output / "per_class_metrics.csv", per_class)
    return metrics


def summarize(metrics):
    groups = {}
    for row in metrics:
        group = (row["method"], row["target_known_acceptance"])
        groups.setdefault(group, []).append(row)

    summary = []
    for (method, target), rows in groups.items():
        if {row["unknown_class_id"] for row in rows} != set(ACTIVITIES):
            raise RuntimeError(f"Incomplete LOCO coverage for {method}, {target}")
        result = {"method": method, "target_known_acceptance": target, "loco_runs": len(rows)}
        for field in SUMMARY_FIELDS:
            values = [row[field] for row in rows if row[field] is not None]
            result[f"{field}_mean"] = mean(values) if values else None
            result[f"{field}_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(result)
    return summary


def main():
    if DEST.exists():
        raise FileExistsError(f"Final results already exist at {DEST}")

    settings = load_settings()
    names = {UNKNOWN: "Unknown"}
    for line in (DATA / "activity_labels.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            activity, name = line.split(maxsplit=1)
            names[int(activity)] = name
    if set(names) != set(ACTIVITIES) | {UNKNOWN}:
        raise ValueError("Unexpected HAPT activity labels")

    X_train, y_train, train_subjects = load_split("train", 7767, 21)
    X_test, y_test, test_subjects = load_split("test", 3162, 9)
    if set(train_subjects) & set(test_subjects):
        raise ValueError("Training and test subjects overlap")

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="part_a_run_", dir=DEST.parent) as directory:
        output = Path(directory)
        metrics = evaluate(
            output, settings, names, X_train, y_train, X_test, y_test, test_subjects
        )
        summary = summarize(metrics)
        write_csv(output / "summary.csv", summary)
        (output / "thresholds.json").write_text(json.dumps({
            activity: config["thresholds"] for activity, config in settings.items()
        }, indent=2) + "\n", encoding="utf-8")
        (output / "run_config.json").write_text(json.dumps({
            "dataset": "UCI HAPT, official train and test split",
            "train_subjects": sorted(set(map(int, train_subjects))),
            "test_subjects": sorted(set(map(int, test_subjects))),
            "scaler": "StandardScaler fitted on known training rows",
            "solver": "lbfgs",
            "max_iter": 2000,
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
            "frozen_development_settings": settings,
        }, indent=2) + "\n", encoding="utf-8")
        output.rename(DEST)

    print("\nMean across 12 withheld activities")
    print(f"{'Method':<32} {'Target':>7} {'Known accept.':>14} {'Unknown recall':>15} {'Open F1':>9}")
    for row in summary:
        target = row["target_known_acceptance"]
        target_label = "none" if target is None else f"{target:.0%}"
        print(
            f"{row['method']:<32} {target_label:>7} "
            f"{row['known_acceptance_rate_mean']:>14.2%} "
            f"{row['unknown_recall_mean']:>15.2%} "
            f"{row['overall_open_set_macro_f1_mean']:>9.4f}"
        )
    print(f"\nSaved final results to {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
