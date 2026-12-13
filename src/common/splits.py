"""Generate the HAPT LOCO training and validation folds from the official Train set.

Run from the project root with `python -m src.common.splits`, or execute
`%run src/common/splits.py` in the ece4450j Jupyter kernel.

Each fold_* directory contains Train/*_train.txt and Validation/*_val.txt.
The X, y, and subject_id files preserve the original HAPT text rows. The
row_index files contain zero-based indices into the official Train files.
Fit any model-specific transform on X_train within the fold, and use subject
IDs only for auditing.
"""

import csv
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RANDOM_STATE = 42
FOLD_COUNTS = (3, 4)
CLASS_IDS = tuple(range(1, 13))
TRAIN_FIELDS = ("X", "y", "subject_id")


def load_hapt_train(data_dir):
    train_dir = data_dir / "Train"
    X = np.loadtxt(train_dir / "X_train.txt", dtype=np.float64, ndmin=2)
    y = np.loadtxt(train_dir / "y_train.txt", dtype=np.int64)
    subjects = np.loadtxt(train_dir / "subject_id_train.txt", dtype=np.int64)
    activities = {}
    with (data_dir / "activity_labels.txt").open(encoding="utf-8") as labels:
        for line in labels:
            class_id, label = line.split()
            activities[int(class_id)] = label.title().replace("_", "-")

    if X.shape[1] != 561 or y.shape != (len(X),) or subjects.shape != y.shape:
        raise ValueError("Expected 561 features and one label and subject ID per row.")
    if not np.isfinite(X).all():
        raise ValueError("HAPT Train contains non-finite features.")
    if tuple(np.unique(y)) != CLASS_IDS or tuple(sorted(activities)) != CLASS_IDS:
        raise ValueError("Expected HAPT activity IDs 1 through 12.")
    if len(np.unique(subjects)) != 21:
        raise ValueError("Expected 21 subjects in the official HAPT Train set.")
    return X, y, subjects, activities


def iter_loco_folds(y, subjects, withheld_id, n_splits):
    """Yield pairs of row indices into the original HAPT Train arrays."""
    known_rows = np.flatnonzero(y != withheld_id)
    known_y = y[known_rows]
    known_subjects = subjects[known_rows]
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )
    splits = list(splitter.split(known_rows, known_y, groups=known_subjects))
    val_indices = np.concatenate([val for _, val in splits])
    if not np.array_equal(np.sort(val_indices), np.arange(len(known_rows))):
        raise RuntimeError("Expected exactly one validation assignment per known row.")

    for train, val in splits:
        if not len(train) or not len(val):
            raise RuntimeError("Both fold partitions must contain data.")
        if np.intersect1d(known_subjects[train], known_subjects[val]).size:
            raise RuntimeError("A subject appears in both training and validation.")
        yield known_rows[train], known_rows[val]


def load_train_text(train_dir, n_rows):
    """Keep the official text representation, including full feature precision."""
    source = {}
    for field in TRAIN_FIELDS:
        path = train_dir / f"{field}_train.txt"
        with path.open("rb") as input_file:
            lines = input_file.readlines()
        if len(lines) != n_rows or any(not line.strip() for line in lines):
            raise ValueError(f"Expected {n_rows} data lines in {path}.")
        source[field] = lines
    source["row_index"] = [f"{index}\n".encode("ascii") for index in range(n_rows)]
    return source


def save_fold(path, source, train_rows, val_rows):
    for directory, suffix, rows in (
        ("Train", "train", train_rows),
        ("Validation", "val", val_rows),
    ):
        split_dir = path / directory
        split_dir.mkdir(parents=True, exist_ok=True)
        for field, lines in source.items():
            target = split_dir / f"{field}_{suffix}.txt"
            # Publish each file only after all selected rows have been written.
            temp = NamedTemporaryFile(dir=split_dir, suffix=".tmp", delete=False)
            temp_path = Path(temp.name)
            try:
                with temp:
                    temp.writelines(lines[index] for index in rows)
                temp_path.replace(target)
            finally:
                temp_path.unlink(missing_ok=True)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def generate_splits(source, y, subjects, activities, output_dir, n_splits):
    fold_root = output_dir / f"{n_splits}-fold"
    class_stats = []
    subject_stats = []
    for withheld_id in CLASS_IDS:
        loco_name = f"LOCO{withheld_id}-{activities[withheld_id]}"
        loco_dir = fold_root / loco_name
        loco_dir.mkdir(parents=True, exist_ok=True)
        splits = iter_loco_folds(y, subjects, withheld_id, n_splits)
        for fold, (train_rows, val_rows) in enumerate(splits, start=1):
            save_fold(loco_dir / f"fold_{fold}", source, train_rows, val_rows)
            for split, rows in (("train", train_rows), ("val", val_rows)):
                prefix = (withheld_id, loco_name, fold, split)
                counts = np.bincount(y[rows], minlength=max(CLASS_IDS) + 1)
                for class_id in CLASS_IDS:
                    count = counts[class_id]
                    class_stats.append(
                        (*prefix, class_id, activities[class_id], count, count / len(rows))
                    )
                    if class_id != withheld_id and count == 0:
                        warnings.warn(
                            f"{n_splits}-fold {loco_name}, fold {fold} {split}: "
                            f"no windows for known class {class_id} ({activities[class_id]})."
                        )
                ids, counts = np.unique(subjects[rows], return_counts=True)
                subject_stats.extend((*prefix, sid, count) for sid, count in zip(ids, counts))

    prefix_header = ("withheld_class_id", "loco", "fold", "split")
    write_csv(
        fold_root / "class_distribution.csv",
        (*prefix_header, "class_id", "activity", "n_windows", "window_fraction"),
        class_stats,
    )
    write_csv(
        fold_root / "subject_distribution.csv",
        (*prefix_header, "subject_id", "n_windows"),
        subject_stats,
    )
    print(f"{n_splits}-fold: saved {len(CLASS_IDS) * n_splits} folds to {fold_root}")


def main():
    data_dir = PROJECT_ROOT / "data/raw/HAPT"
    X, y, subjects, activities = load_hapt_train(data_dir)
    source = load_train_text(data_dir / "Train", len(y))
    print(f"HAPT Train: {len(X)} windows, {X.shape[1]} features, "
          f"{len(np.unique(subjects))} subjects")
    print(f"NumPy {np.__version__}, scikit-learn {sklearn.__version__}, "
          f"StratifiedGroupKFold shuffle=True random_state={RANDOM_STATE}")
    for n_splits in FOLD_COUNTS:
        generate_splits(source, y, subjects, activities, PROJECT_ROOT / "data/preprocessed", n_splits)


if __name__ == "__main__":
    main()
