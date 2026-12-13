# 11 × One-Class SVM — Method Notes

## Primary configuration
- Kernel: RBF
- gamma: `scale`
- nu: `0.05`
- Feature preprocessing: StandardScaler, fitted separately on each training fold and on the full known training set for final fitting.
- Validation: 3-fold subject-grouped OOF validation, using the existing `data/preprocessed/3-fold` files.
- LOCO: 12 runs, one withheld HAPT activity per run.
- Acceptance targets: 90%, 95%, 98%; primary target 95%.

## Method
For each LOCO run, the withheld class is removed before fitting or calibration. One One-Class SVM is trained for each of the remaining 11 known classes. Each fold's scaler and models are fitted only on that fold's training rows. All validation rows are scored by all 11 models to produce out-of-fold decision scores.

For model/class `c`, its score median and IQR are calculated only from OOF validation rows whose true label is `c`:

`z_c(x) = (decision_score_c(x) - median_c) / (IQR_c + epsilon)`

The novelty score is:

`u(x) = -max_c z_c(x)`

Larger novelty scores indicate greater evidence that a sample is unknown. The threshold for target known acceptance `q` is the `q`-quantile of known OOF novelty scores. A test sample is rejected when `u(x) > threshold(q)`. Otherwise, it is assigned to the class model with the largest normalized decision score.

## Leakage prevention
- The withheld activity is excluded from all fold training and validation rows.
- The scaler is fitted only on the relevant training rows.
- OOF normalization statistics and thresholds use known validation samples from the 21 training subjects only.
- The official 9-subject test set is used only after thresholds and final models are frozen.

## Interpretation and limitations
One-Class SVM is a class-specific novelty-detection extension of the SVM family; do not claim that the exact One-Class SVM method was taught unless the lecture materials explicitly show it. The method is evaluated only on the 12 HAPT activities and the stated subject split. Performance does not establish rejection of arbitrary real-world activities. Rare transition classes and the 561-dimensional feature space may make some class-specific boundaries unstable.
