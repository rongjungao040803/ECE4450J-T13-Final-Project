"""Shared closed-set Logistic Regression protocol for Route A and Route B2."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_closed_set_pipeline(C, settings, random_state):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            class_weight=settings["class_weight"],
            solver=settings["solver"],
            max_iter=settings["max_iter"],
            random_state=random_state,
        ),
    )


def select_and_fit_closed_set_lr(X, y, folds, known_rows, settings, random_state):
    """Select C on pooled known OOF macro-F1 and refit on every known row."""
    known_ids = np.unique(y[known_rows])
    candidates = sorted(settings["C_grid"])
    oof = np.zeros((len(candidates), len(y)), dtype=y.dtype)
    for train, validation in folds:
        # Every candidate uses identical fold-local feature scaling.
        scaler = StandardScaler().fit(X[train])
        train_scaled = scaler.transform(X[train])
        val_scaled = scaler.transform(X[validation])
        for i, C in enumerate(candidates):
            classifier = make_closed_set_pipeline(C, settings, random_state).steps[-1][1]
            classifier.fit(train_scaled, y[train])
            oof[i, validation] = classifier.predict(val_scaled)

    if np.any(oof[:, known_rows] == 0):
        raise ValueError("Missing closed-set OOF predictions for a known row.")
    scores = [
        f1_score(y[known_rows], predictions[known_rows], labels=known_ids,
                 average="macro", zero_division=0)
        for predictions in oof
    ]
    # np.argmax takes the first maximum, so a tied score selects the smallest C.
    selected_index = int(np.argmax(scores))
    selected = candidates[selected_index]
    final = make_closed_set_pipeline(selected, settings, random_state)
    final.fit(X[known_rows], y[known_rows])
    records = [
        {"C": C, "known_oof_macro_f1": float(score), "selected": i == selected_index}
        for i, (C, score) in enumerate(zip(candidates, scores))
    ]
    return final, selected, records, oof[selected_index, known_rows]
