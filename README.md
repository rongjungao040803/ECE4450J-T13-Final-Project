# Open-Set Human Activity Recognition Across Unseen Users

> **Project:** Introduction to Machine Learning — Final Project, Fall 2026  
> **Dataset:** UCI Smartphone-Based Recognition of Human Activities and Postural Transitions (HAPT)  
> **Team:** Team 13 — Jacob Raby, Gao Rongjun, Jian Yuhao  
> **Project status:** Implementation and final evaluation
>
> This README is the team's execution checklist. Work through the tasks in order, keep the protocol fixed, and do not mark a task complete until its output has been checked.

---

## 1. Project Goal

### 1.1 Main research question

**Can a machine learning model recognize activities it has learned while rejecting an activity class that was completely withheld during training, when evaluated on previously unseen users?**

This is an **open-set recognition** task.

For each experiment run:

- The model is trained on **11 known activity classes**.
- One of the 12 HAPT activity classes is completely excluded from model training and validation.
- At test time, the model must:
  - assign one of the 11 known labels to a known activity; or
  - output `Unknown` for the withheld activity.

The withheld activity is not a thirteenth activity recorded by HAPT. It is one of the dataset's existing 12 activities, deliberately treated as unknown in that run.

### 1.2 Evaluation plan: 12-fold Leave-One-Class-Out

We will repeat the experiment 12 times:

- Run 1: Activity 1 is unknown; the other 11 activities are known.
- Run 2: Activity 2 is unknown; the other 11 activities are known.
- Continue until every activity has been the unknown class once.

This is called **Leave-One-Class-Out (LOCO)** evaluation.

It prevents the project from relying on one convenient unknown class. It also lets us investigate whether basic activities and postural transitions differ in how easily they are rejected as unknown.

### 1.3 Research questions

- **RQ1 — Method comparison:** Which approach best distinguishes known activities from a withheld activity: Logistic Regression with a probability threshold, an improved pooled kNN gate followed by multinomial Logistic Regression, or an ensemble of 11 One-Class SVMs?
- **RQ2 — Threshold trade-off:** How does the target known-activity acceptance rate affect the balance between rejecting unknown activities and accidentally rejecting known activities?
- **RQ3 — Activity-type analysis:** Are postural transitions more difficult to reject as unknown than basic activities?

### 1.4 What the project will and will not claim

The project evaluates whether a model can reject one of the **12 HAPT activity classes** when that class is withheld from training. It does not prove that the model can reject every possible real-world activity, every sensor distribution shift, or arbitrary unseen behaviour.

---

## 2. Dataset

### 2.1 Dataset source

Use the official UCI HAPT dataset:

- Dataset page: <https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions>
- DOI: <https://doi.org/10.24432/C54G7M>
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset contains 10,929 activity windows from 30 volunteers. Each window is represented by 561 time- and frequency-domain features derived from waist-mounted smartphone accelerometer and gyroscope signals. The sensor signals were recorded at 50 Hz; the windows are 2.56 seconds long with 50% overlap.

The official dataset split is participant-independent: 70% of participants are assigned to the training set and 30% to the test set. With 30 participants, this corresponds to 21 training subjects and 9 held-out test subjects. **Use the supplied train/test files; do not create a random row-level split.**

### 2.2 Activity labels

|  ID | Activity           | Group      |
| --: | ------------------ | ---------- |
|   1 | Walking            | Basic      |
|   2 | Walking Upstairs   | Basic      |
|   3 | Walking Downstairs | Basic      |
|   4 | Sitting            | Basic      |
|   5 | Standing           | Basic      |
|   6 | Laying             | Basic      |
|   7 | Stand-to-Sit       | Transition |
|   8 | Sit-to-Stand       | Transition |
|   9 | Sit-to-Lie         | Transition |
|  10 | Lie-to-Sit         | Transition |
|  11 | Stand-to-Lie       | Transition |
|  12 | Lie-to-Stand       | Transition |

### 2.3 Required data files

Download and extract the official HAPT dataset into `data/raw/HAPT/`. The supplied files should include:

```text
data/raw/HAPT/
├── Train/
│   ├── X_train.txt
│   ├── y_train.txt
│   └── subject_id_train.txt
├── Test/
│   ├── X_test.txt
│   ├── y_test.txt
│   └── subject_id_test.txt
├── activity_labels.txt
└── features.txt
```

The official archive may contain additional files. Keep them unchanged.

### 2.4 Data validation checklist

- [ ] Download the dataset from the official UCI page.
- [ ] Extract it to `data/raw/HAPT/`.
- [ ] Confirm that `X_train` and `X_test` each have 561 feature columns.
- [ ] Confirm that the number of rows in each `X` file matches its `y` and subject-ID files.
- [ ] Confirm that there are 12 activity labels and that the IDs map to the names in Section 2.2.
- [ ] Confirm that there are no missing or non-finite feature values.
- [ ] Confirm that the training and test subject IDs do not overlap.
- [ ] Confirm that the supplied split contains 21 training subjects and 9 test subjects.
- [ ] Print the number of windows per activity in the training and test sets.
- [ ] Save the validation summary to `results/data_validation_summary.txt`.
- [ ] Save the activity distribution figure to `figures/dataset_class_distribution.png`.
- [ ] Record any discrepancy instead of silently changing the dataset.

**Important:** The HAPT feature vectors are already normalized and bounded in the supplied dataset. If we apply `StandardScaler`, it must still be fitted only on the current training fold and then applied to that fold's validation data or the final test data. Do not fit a scaler on the full dataset.

---

## 3. Team Division and Ownership

Each member owns **one complete technical route**. The two additional team-wide work packages below are separate responsibilities; they do not replace the technical contribution required from each member.

### 3.1 Three individual technical routes

| Technical route                                                        | Owner                       | Expected workload | Sign-up                          |
| ---------------------------------------------------------------------- | --------------------------- | ----------------: | -------------------------------- |
| A. Logistic Regression + Probability Threshold                         | `[Name — volunteer]`        |               Low | Self-claim                       |
| B. Improved Pooled kNN Gate + Multinomial Logistic Regression | `[Name — volunteer]`        |            Medium | Self-claim                       |
| C. 11 × One-Class SVM                                                  | `[Name — remaining member]` |              High | Assigned to the remaining member |

**Sign-up rule:** The Logistic Regression and pooled kNN routes are the two lighter routes and should be claimed voluntarily first. The remaining member takes the One-Class SVM route. Fill in the names before implementation starts.

### 3.2 Two separate cross-team work packages

| Work package                                                | Lead owner | Recommended assignment                 |
| ----------------------------------------------------------- | ---------- | -------------------------------------- |
| D. Cross-route results integration and comparative analysis | `[Name]`   | Recommended: pooled kNN owner                 |
| E. Presentation and final deliverables assembly             | `[Name]`   | Recommended: Logistic Regression owner |

These are coordination roles, not permission for one person to do everybody else's work:

- Each model owner must provide their own code, results, figures, method explanation, and interpretation.
- The results lead combines the three routes and writes the cross-method comparison; they do not rerun or invent another member's experiments.
- The deliverables lead assembles and checks the final files; they do not write the other members' technical sections on their behalf.
- All three members must review the final report and slides and understand the complete workflow.

### 3.3 Shared responsibilities — all three members

- [ ] Agree on the dataset version, class IDs, subject split, random seed, validation protocol, metrics, and output-file format before separate model development.
- [ ] Create and test the shared data-loading and split utilities.
- [ ] Review the other two routes' method descriptions for technical accuracy.
- [ ] Verify that all reported values can be regenerated from saved outputs.
- [ ] Prepare for questions about the complete project, not only each person's own method.

### 3.4 Individual contribution evidence

Every member must have a substantive technical or analytical artifact. Keep evidence such as:

- code files and meaningful commits;
- notebooks or experiment logs;
- saved model outputs and figures;
- a written method explanation;
- a report section with interpretation;
- a record of debugging, verification, or analysis.

Slide formatting alone is not a sufficient individual contribution.

---

## 4. Freeze the Shared Experimental Protocol Before Coding

**Do not let the three method owners independently invent different data splits or metrics.** Complete this section together first.

### 4.1 Fixed settings

Create `configs/project.yaml` and record at least:

```yaml
random_seed: 42
n_group_folds: 3
unknown_class_ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
primary_known_acceptance_target: 0.95
acceptance_targets: [0.90, 0.95, 0.98]
n_activity_classes: 12
n_features: 561
```

If the team changes any setting, update the configuration and README before running the final experiments. Record the Route B fixed auxiliary settings, Train-only neighbor search, LR search and numerical constants before evaluation; save the resolved settings after selection and before Test is read. If the original Route B test results have already been inspected, disclose the revision and treat comparisons on the same test set as exploratory unless a new independent evaluation set is available.

### 4.2 Subject-independent validation

- Use the official 21-subject training set for development.
- Use the official 9-subject test set only for final evaluation.
- Within the 21 training subjects, use 3-fold `StratifiedGroupKFold` where feasible.
- Use subject ID as the group variable.
- Keep every window from one subject in the same fold.
- Check the class distribution in every fold. Rare classes may make perfect stratification impossible; report any limitation and use a documented group-based fallback if required.
- Subject ID is not appended to the 561-dimensional feature vector. Route B additionally uses reference-subject IDs to construct cross-subject neighborhood radii and support; it does not use the query subject ID as a predictive feature.

### 4.3 One LOCO run

For each `unknown_class_id = k` from 1 to 12:

1. Load the official training set.
2. Remove every training row whose label is `k`.
3. The remaining 11 labels are the known classes for this run.
4. Use only those 11 known classes for model fitting, hyperparameter selection, and threshold calibration.
5. Do not use any row from class `k` in training or validation.
6. Use the training subjects' group folds to generate out-of-fold validation scores for known samples.
7. Select the model settings and rejection threshold using training-subject validation scores only.
8. Refit the final model or models using all available training-subject rows from the 11 known classes.
9. Evaluate once on the official test subjects:
   - test rows from the 11 known classes remain known;
   - test rows from class `k` are mapped to `Unknown`.
10. Save predictions, scores, metrics, configuration, and runtime for this LOCO run.

Repeat for all 12 class IDs.

**Test-set rule:** The 12 LOCO evaluations are a pre-defined evaluation plan. Do not change model settings, thresholds, or methods after inspecting test results. The test results are for reporting and analysis, not tuning.

### 4.4 Threshold calibration shared by all routes

The three open-set routes produce different confidence or distance scores. Convert each method's output into one scalar **novelty score** `u(x)` where a larger value always means “more likely to be unknown”.

For a target known-acceptance rate `q`:

```text
threshold(q) = q-th quantile of novelty scores from known out-of-fold validation samples

if novelty_score(x) > threshold(q):
    prediction = "Unknown"
else:
    prediction = method_specific_known_class_prediction(x)
```

Use `q = 0.95` for the primary comparison. Also evaluate `q = 0.90` and `q = 0.98` for Experiment 2. For example, the 95th percentile threshold is selected so that approximately 95% of known validation samples fall on the accepted side of the threshold.

Use the following score conventions:

- **Logistic Regression:** `u(x) = 1 - max_class_probability(x)`.
- **Pooled kNN:** use the single LDA-space pooled distance score with the configured PCA contribution and bounded transition credit defined in Section 6.
- **One-Class SVM:** normalize each class model's decision score using that model's out-of-fold validation median and IQR; `u(x)` is the negative of the largest normalized decision score across the 11 models.

For One-Class SVM normalization, use `(score - validation_median) / (validation_IQR + epsilon)`, with a small documented `epsilon` to avoid division by zero. For distance scores, a smaller value is more known-like; for One-Class SVM scores, a larger decision score is more known-like. The definitions above make the final novelty score direction consistent.

Rules:

- Use out-of-fold predictions/scores from the 21 training subjects only.
- Exclude the current LOCO unknown class from all training and threshold-calibration data.
- Never use the held-out unknown class's samples or labels to choose a threshold.
- Report the _actual_ known acceptance rate achieved on the final test set; it will not necessarily equal the validation target.
- Save the novelty score and selected threshold for every test row.

Each route must document its novelty score, normalization statistics, threshold, and final known-class assignment rule.

---

## 5. Technical Route A — Logistic Regression + Probability Threshold

**Owner:** `[Name]`  
**Purpose:** Establish a simple, course-taught open-set baseline.

### 5.1 Method

1. Train a multiclass Logistic Regression classifier using only the 11 known classes.
2. Use the predicted class probabilities as a confidence score.
3. Let `p_max(x)` be the largest predicted class probability.
4. Define the novelty score as `u(x) = 1 - p_max(x)`. A larger value means lower confidence.
5. Calibrate a rejection threshold from out-of-fold known validation samples only.
6. If the sample is below the confidence requirement, output `Unknown`; otherwise output the class with the highest probability.

Decision rule (equivalent to the shared novelty-score rule in Section 4.4):

```text
novelty_score = 1 - max(class_probabilities)

if novelty_score > novelty_threshold:
    prediction = "Unknown"
else:
    prediction = argmax(class_probabilities)
```

The threshold is a rejection heuristic, not a probability that the sample truly belongs to an unknown activity. A closed-set Logistic Regression model can still be highly confident on an unknown activity; this is an important limitation to discuss.

### 5.2 TODO list

- [ ] Create `src/logistic_regression/`.
- [ ] Implement a pipeline containing fold-fitted feature scaling and multinomial Logistic Regression.
- [ ] Implement the majority-class naive baseline using only the current LOCO run's known training labels.
- [ ] Implement the closed-set Logistic Regression baseline by disabling the rejection threshold.
- [ ] Use only the 11 known labels in each LOCO run.
- [ ] Start with `class_weight=None` so the primary experiment isolates open-set rejection rather than adding a separate class-balancing intervention.
- [ ] Select `C` from a small pre-declared grid, for example `{0.01, 0.1, 1, 10}`, using training-subject validation only.
- [ ] Generate out-of-fold probabilities for known validation samples.
- [ ] Calculate `p_max` and the novelty score `1 - p_max`.
- [ ] Select the primary threshold from the 95% known-acceptance operating point.
- [ ] Calculate additional thresholds for 90% and 98% known acceptance.
- [ ] Refit Logistic Regression on all 21 training subjects' known-class data for the current LOCO run.
- [ ] Evaluate on the 9 test subjects, mapping the withheld activity to `Unknown`.
- [ ] Save the predicted label, maximum probability, novelty score, and threshold decision for every test row.
- [ ] Save metrics for each of the 12 LOCO runs.
- [ ] Save a configuration file containing the selected `C`, scaler settings, thresholds, seed, and unknown class ID.
- [ ] Check that no test label or test score was used to choose `C` or a threshold.
- [ ] Write a short explanation of why a high maximum probability does not guarantee that an activity is known.
- [ ] Record at least two representative errors, if available.

### 5.3 Required outputs

```text
results/logistic_regression/
├── loco_metrics.csv
├── per_class_metrics.csv
├── predictions/
│   ├── unknown_01.csv
│   ├── unknown_02.csv
│   └── ... unknown_12.csv
├── thresholds.json
├── run_config.json
└── method_notes.md
```

---

## 6. Technical Route B — Improved Pooled kNN Gate + Multinomial Logistic Regression

**Owner:** `[Name]`

**Implementation:** `src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb` (self-contained Route B implementation; the Notebook defines its own loading, grouped splitting, gate, LR optimization, evaluation and plotting functions).

Route B is a two-stage open-set recognition method, combining distance-based novelty detection with supervised multiclass classification. Route B has one gate that computes one novelty score per window. The gate rejects a window as `Unknown` when the score exceeds its calibrated threshold. Multinomial Logistic Regression classifies each accepted window into one of the 11 known activities.

### 6.1 Stage 1 — Improved pooled kNN novelty detection

1. Fit `StandardScaler` and regularized LDA on each fitting partition. The LDA implementation forms a pooled within-class covariance matrix, shrinks it toward a scaled identity matrix (configured shrinkage 0.05), whitens via Cholesky decomposition, and applies SVD to the whitened class centers weighted by the square roots of class counts. Retain `n_classes - 1` directions (10 in the final LOCO, 9 in a two-class-withheld proxy episode). Pool all fitting windows in a Euclidean nearest-neighbor index. The base term is `log(d + 1e-8)`, where `d` is the mean of the `k` nearest distances or the `k`-th nearest distance.
2. Compute a bounded credit for a query whose nearest activity is a transition. Find that activity's nearest window and its nearest window from a different reference subject, considering up to 48 same-activity neighbors. Scale the second distance by that activity's 90th percentile cross-subject nearest-neighbor radius. For ratio `r`, cutoff `c`, and nearest competing activity distance divided by the nearest activity distance `g`, the credit uses `clip((1.35 - r/c)/0.8, 0, 1)` times `clip((g - 1)/0.10, 0, 1)`. Multiply by the configured credit strength and `1 + 0.35 × clip(log2(median_transition_count / activity_count), -1, 1)`. Set the credit to zero if there is no cross-subject support. When neighbor agreement is enabled, multiply the gap term by `clip(0.35 + 0.45 × PCA agreement + 0.35 × LDA agreement, 0, 1)`. Each agreement is the fraction of the nine nearest windows in that space belonging to the nearest LDA activity.
3. For settings with a PCA term or neighbor agreement, fit 48 PCA components on the same standardized training partition. Divide each coordinate by its explained variance to the power 0.25. For `pca_density`, the extra term is the log mean ratio of the query's nine nearest distances to their cross-subject ninth-neighbor radii. For `pca_and_residual`, use 0.6 times the log mean PCA distance relative to the median reference radius, plus 0.4 times the log LDA off-plane residual norm relative to its training median. A `none` setting contributes zero. The **one novelty score** is the log pooled distance plus the weighted extra term minus the transition credit. Use `1e-8` for numerical stability.
4. Select `k` and distance aggregation using the Train-only proxy procedure below. Keep the other LOCO gate settings loaded from `configs/project.yaml` fixed. On each shared three-fold split, fit the gate on the known training subjects and score the held-out known subjects. Compute the 90%, 95%, and 98% quantiles of the pooled known OOF scores using `pooled_knn.quantile_method` (intended setting: `linear`). The 95% calibration target is primary. Refit one gate on all 11 known classes and reuse it at the three thresholds.

#### Train-only proxy selection of k and aggregation

- Search `k ∈ {3, 9, 21, 35}` and aggregation in `{kth, mean}` (eight candidates). The original YAML values of `k` and `aggregation` are overwritten in memory by the selected values; the Notebook does not rewrite the input YAML.
- Construct 24 unordered activity pairs deterministically: adjacent IDs on a cyclic list within each activity group, plus two cross-group pairs per basic activity. Evaluate both directions of each pair, so each true withheld activity has four proxy unknown activities. The other activity in the pair acts as proxy Unknown; neither member of the pair is included in the reference fitting partition.
- For each pair, construct three subject-grouped stratified folds on the remaining ten reference classes. Start at seed 42 and try seeds 43–51 only if necessary to ensure that all ten classes appear in every fit partition. Use the same pairwise fitted reference for both directions. Score validation-subject windows excluding the true withheld activity; label the proxy activity positive for novelty detection and the other ten classes negative. Pool OOF scores before calculating each proxy metric.
- Rank candidates by the mean across the four proxy activities, in descending lexicographic order: `partial_auroc_at_97` (scikit-learn standardized partial AUROC with `max_fpr=0.03`), `proxy_recall_at_97` (maximum proxy recall with known false rejection rate ≤ 0.03), `proxy_recall_at_985` (maximum proxy recall with known false rejection rate ≤ 0.015), and `proxy_auroc` (full AUROC). Break remaining ties by smaller `k`, then aggregation in ascending string order (`kth` before `mean`).
- The proxy operating points prioritize low false rejection rates during neighbor selection; they are not the final 90%, 95%, and 98% quantile calibration targets. Formal known-only OOF calibration uses the shared LOCO folds, which are distinct from the pairwise proxy folds.
- Save the proxy-level scores, candidate ranking, resolved configuration and selected gate settings before final fitting. The current true withheld activity never contributes fitting or scoring samples in its own LOCO selection direction. Other LOCO directions may use that activity as known or proxy, as required by the predefined protocol.

The other auxiliary and transition-credit settings were established in earlier development and are read from YAML, not searched by the current Notebook. The official Test was inspected during earlier method development, so the rerun on that split is exploratory; the Train-only search in the current run does not remove historical test-driven selection bias.

#### Observed gate settings in the supplied Notebook run

The table below records the resolved settings displayed in the saved Notebook output (cell 8), not a hard-coded replacement for the proxy search. On a new run, use the actual `gate_selected_configs.csv` and `experiment_protocol.json` if the selected values differ.

| LOCO ID | k | Aggregation | Extra term | Extra weight | Credit strength | Support cutoff | Neighbor agreement |
|---|---:|---|---|---:|---:|---:|---|
| 1 | 21 | kth | `pca_density` | 1 | 0.5 | 1.2 | Yes |
| 2 | 35 | kth | `pca_density` | 1 | 0.5 | 1.2 | Yes |
| 3 | 35 | kth | `none` | 0 | 0.19 | 1.2 | No |
| 4 | 35 | kth | `pca_and_residual` | 0.65 | 0.19 | 1.2 | Yes |
| 5 | 9 | mean | `none` | 0 | 0.34 | 0.95 | No |
| 6 | 35 | kth | `pca_density` | 0.65 | 0.5 | 1.2 | Yes |
| 7 | 35 | kth | `none` | 0 | 0.19 | 0.95 | No |
| 8 | 35 | kth | `pca_density` | 1 | 0.34 | 1.2 | Yes |
| 9 | 35 | kth | `pca_density` | 1 | 0.5 | 1.2 | Yes |
| 10 | 9 | kth | `pca_and_residual` | 0.35 | 0.34 | 1.2 | Yes |
| 11 | 35 | kth | `none` | 0 | 0.5 | 1.2 | No |
| 12 | 3 | kth | `pca_density` | 0.35 | 0.5 | 1.2 | Yes |

### 6.2 Stage 2 — Multinomial Logistic Regression

- Search the 36 combinations of `C ∈ {0.01, 0.1, 1, 10}`, penalty in `{L2, L1, Elastic Net}` and class weighting proportional to `n_class^-a` for `a ∈ {0, 0.5, 1}`. Use `l1_ratio = 0.5` for Elastic Net and normalize training weights to mean one in each fit.
- Fit the LR scaler and classifier separately on every subject-grouped fold using all 11 known classes. Require the optimization residual to be at most `3e-5` in all three folds. Choose the highest pooled known OOF Macro-F1 among eligible configurations. Break ties by smaller `C`, then smaller weight exponent, then L2, L1 and Elastic Net in that order. Refit the selected pipeline on all known Train rows. Use seed 42 throughout.
- Train the weighted softmax models with the custom batched full-gradient accelerated proximal-gradient solver implemented in PyTorch (CPU or CUDA). It uses L1 soft-thresholding, L2 gradient regularization, acceleration and backtracking; the intercept is not regularized. The convergence tolerance and maximum iterations are read from `pooled_knn_stage2_lr`. Check the final refit against the same tolerance and fail if it does not converge. Exact ties in OOF Macro-F1 are resolved by the configured grid order. Store the fitted coefficients and intercept in a scikit-learn `LogisticRegression` inference pipeline; its `solver` field is not the actual training solver.
- Freeze the detector, thresholds, and LR before reading Test. Pass a window's original 561 features to the fitted LR pipeline only when the single pooled kNN score is at or below the threshold. Record exactly one Route B prediction for each Test row at each calibration target.

### 6.3 Run and audit

- Use `configs/project.yaml` and run `src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb` top to bottom in `ece4450j`. The Notebook locates the repository by searching parent directories for that YAML and `data/raw/HAPT/Train/`.
- In addition to the shared configuration, the Notebook requires `pooled_knn` keys `compute_threads`, `lda_shrinkage`, `pca_components`, `quantile_method`, and `loco_settings` (integer keys 1–12; each setting has `k`, `aggregation`, `auxiliary`, `auxiliary_weight`, `rescue_strength`, `support_cutoff`, `neighbor_agreement`). It also requires `pooled_knn_stage2_lr` keys `C_grid`, `inverse_frequency_exponents`, `penalty_grid`, `elasticnet_l1_ratio`, `convergence_tolerance`, and `max_iterations`. Keep the tested YAML with the project; the uploaded Notebook does not embed all of its input values.
- If changing only the figure style, rerun the plotting block of cell 14 after its required tables and arrays are available. This does not require retraining. Use the SVG/Times New Roman export convention below for the revised plots.
- Audit that the fit and validation subjects are disjoint and that the withheld class is excluded from all fitting and calibration. Compare the fold rows with the preprocessed 3-fold files when available.
- Inspect per-class Recall, the basic-versus-transition breakdown, and at least two representative errors when available. Attribute end-to-end fitting and prediction time to one LOCO at a time. Prediction timing includes the gate plus LR on accepted windows.

### 6.4 Required outputs

```text
results/pooled_knn_lr/
├── loco_metrics.csv                 # 36 rows, method pooled_knn_lr
├── primary_summary.csv
├── threshold_sensitivity.csv
├── per_class_metrics.csv
├── confusion_matrix.csv
├── activity_recall_summary.csv
├── activity_group_metrics.csv
├── stage1_known_acceptance_by_activity.csv
├── primary_confusion_matrix_counts.csv
├── primary_confusion_matrix_row_percent.csv
├── unknown_error_analysis.csv
├── representative_errors.csv
├── gate_k_aggregation_proxy_scores.csv
├── gate_k_aggregation_ranking.csv
├── experiment_protocol.json
├── gate_selected_configs.csv
├── knn_config.json
├── thresholds.json
├── lr_candidate_grid.csv
├── lr_selection.csv
├── lr_selected_configs.csv
├── lr_fold_diagnostics.csv
├── run_config.json
├── training_timings.json
├── method_notes.md
├── oof/                             # known OOF scores and LR predictions
├── predictions/                     # one CSV per LOCO with stable row IDs
└── models/
    ├── knn/                         # one detector per LOCO, 12 joblib files
    └── lr/                          # one LR pipeline per LOCO, 12 joblib files
```

The supplied Notebook currently exports `figures/route_b_pooled_knn_lr_confusion_95.png` and `figures/route_b_pooled_knn_lr_thresholds.png`. For the requested figure-only revision, use Times New Roman and save the following SVG files instead (cell 1: global style; cell 14: plotting/export):

```text
figures/
├── route_b_pooled_knn_lr_confusion_95.svg
└── route_b_pooled_knn_lr_thresholds.svg
```

Use vector cells (`pcolormesh` with `rasterized=False`) rather than `imshow` for the heatmap and disable rasterization for the colorbar. Convert text to SVG paths for portable font appearance, or retain text when downstream editing is needed and the font is installed. This changes presentation only, not predictions or metrics. The original PNG paths remain valid for unmodified historical runs.

The primary confusion matrix pools window/run counts across all 12 LOCO evaluations at the 95% target; its cell labels are counts and its colors are row-normalized percentages. The threshold plot uses the mean actual Known Acceptance Rate and Unknown Recall at each target, equally weighting the 12 LOCO runs. `stage1_known_acceptance_by_activity.csv` instead pools counts for an activity across the 11 runs where it is known; `activity_recall_summary.csv` averages end-to-end per-class recall over those runs. The activity-group analysis weights the six withheld classes in each group equally.

Report the metrics from Section 9. Training time includes proxy gate selection, calibration/refit and LR selection/refit; shared proxy-pair selection time is split equally between the two LOCO directions. The detector is scored once per LOCO on Test and its scoring time is included in prediction time at each threshold. Historical experiments belong outside this run's output directory.

**Current integration gaps:** The supplied `loco_metrics.csv` writer omits `known_frr` and `unknown_far` from the shared schema. Derive them as `1 - known_acceptance_rate` and `1 - unknown_recall` before cross-route integration, or add these two columns before the CSV write in cell 13. The generated `method_notes.md` must name `src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb`; update its reproduction string in cell 15. After adopting the directory names in this README, set the Notebook output path in cell 5 to `out = root / "results/pooled_knn_lr"` and move the Notebook to the new source directory. Update any cross-route aggregation scripts that still reference the previous output directory. These are documentation/output fixes, not changes to the model.

---

## 7. Technical Route C — 11 × One-Class SVM

**Owner:** `[Name]`  
**Purpose:** Learn the region of each known class separately and reject a sample when none of the known-class models accepts it.

One-Class SVM is a specialized extension of the SVM family. The course covers SVM; unless the lecture materials explicitly cover One-Class SVM, describe this route as an extension rather than claiming that the exact method was taught in class.

### 7.1 Method

For each LOCO run:

1. There are 11 known classes.
2. Train one One-Class SVM using only the training samples from known class 1.
3. Repeat for each of the other 10 known classes.
4. At test time, ask all 11 models whether they accept the sample.
5. If no model accepts it, output `Unknown`.
6. If one or more models accept it, assign the class with the strongest normalized decision score.

The 11 One-Class SVMs are **class-specific detectors**, not 11 ordinary multiclass SVM classifiers.

Raw decision scores from different One-Class SVMs may not be directly comparable. Normalize scores using training-subject validation statistics before choosing between multiple accepting models.

### 7.2 Starting settings

Use an RBF kernel. Begin with:

- `gamma="scale"`
- `nu=0.05`
- a small validation-only sensitivity check for `nu`, such as `{0.01, 0.05, 0.10}`, if time permits.

Do not tune on the final test set. Keep the primary setting and any additional setting clearly recorded.

### 7.3 TODO list

- [x] Create `src/one_class_svm/`.
- [x] Implement a shared, fold-fitted feature preprocessing pipeline.
- [x] For each LOCO run, remove the withheld class before any fitting.
- [x] Train exactly 11 One-Class SVM models, one per known class.
- [x] Verify that each One-Class SVM is fitted only with samples belonging to its own known class.
- [x] Use the RBF kernel and record `nu` and `gamma`.
- [x] Generate out-of-fold decision scores on known validation samples.
- [x] For each One-Class SVM, calculate the median and IQR of its decision scores on out-of-fold validation samples belonging to that model's class.
- [x] Normalize each class decision score using `(score - class_validation_median) / (class_validation_IQR + epsilon)`.
- [x] Define the novelty score as the negative of the largest normalized decision score across the 11 models. Larger values must mean “more unknown”.
- [x] Set the rejection threshold to the 95th percentile of known out-of-fold novelty scores for the primary comparison.
- [x] Calibrate the 90% and 98% operating points for Experiment 2.
- [x] At test time, calculate the score from all 11 One-Class SVM models.
- [x] If no known-class model reaches the acceptance threshold, output `Unknown`.
- [x] If multiple models accept, choose the class with the highest normalized decision score.
- [x] Refit the 11 models on all available training-subject samples from their respective known classes.
- [x] Run all 12 LOCO evaluations.
- [x] Save per-model thresholds or normalization statistics, the combined threshold, predictions, and scores.
- [x] Save per-class and overall metrics.
- [x] Record runtime and any convergence or numerical warnings.
- [x] Explain what happens when zero, one, or multiple One-Class SVMs accept a sample.
- [x] Discuss the effect of high dimensionality and limited samples in rare classes.
- [x] Record at least two representative errors, if available.

### 7.4 Required outputs

```text
results/one_class_svm/
├── loco_metrics.csv
├── per_class_metrics.csv
├── predictions/
│   ├── unknown_01.csv
│   ├── unknown_02.csv
│   └── ... unknown_12.csv
├── thresholds.json
├── normalization_stats.json
├── run_config.json
└── method_notes.md
```

---

## 8. Required Experiments

The course project requires at least two question-driven experiments. The following two experiments are the team's primary plan.

### Experiment 1 — Comparison of Open-Set Recognition Methods

**Research question:** Which of the three open-set routes best rejects a withheld activity while preserving recognition of the 11 known activities?

Compare:

1. Majority-class naive baseline (always predicts the most frequent known training class; never rejects).
2. Closed-set Logistic Regression baseline (always predicts one of the 11 known classes; no rejection threshold).
3. Logistic Regression + Probability Threshold.
4. Improved Pooled kNN Gate + Multinomial Logistic Regression.
5. 11 × One-Class SVM.

The first two entries are reference baselines. Routes A, B, and C use the same dataset, held-out activities, and shared calibration targets. Report the fitted LR settings for Routes A and B so their end-to-end results can be interpreted in context.

Keep the following fixed:

- HAPT dataset and official subject split;
- 11 known classes and 1 withheld class per LOCO run;
- 12 LOCO runs;
- 3-fold subject-grouped validation;
- primary known-acceptance target of 95%;
- feature set and evaluation metrics.

Include both a **majority-class naive baseline** and a **closed-set Logistic Regression baseline with no rejection**. The majority baseline always predicts the most frequent known training class. The closed-set Logistic Regression baseline always predicts one of the 11 known classes. Neither baseline can reject an unknown activity; they show why an explicit rejection mechanism is needed.

**Required outputs:**

- [ ] One comparison table with mean and standard deviation across the 12 LOCO runs.
- [ ] Known Acceptance Rate and Unknown Recall for every method.
- [ ] Known-class Macro-F1 and overall open-set Macro-F1.
- [ ] AUROC for known-versus-unknown detection, where supported by the saved novelty scores.
- [ ] Training and prediction runtime.
- [ ] A short explanation of which method performs best and where it fails.
- [ ] Compare the routes at the same calibration targets and interpret the observed trade-off between known acceptance and unknown recall.

### Experiment 2 — Known-Acceptance Threshold Sensitivity

**Research question:** What is the trade-off between rejecting unknown activities and accidentally rejecting known activities?

Evaluate three operating points for each of the three open-set routes.

- 90% target known acceptance;
- 95% target known acceptance;
- 98% target known acceptance.

Change only the target operating point. Keep the dataset, LOCO folds, model settings, and test protocol fixed.

Thresholds must be recalculated from known out-of-fold validation scores only. Do not use unknown test examples to choose a threshold.

**Required outputs:**

- [ ] A table comparing the three operating points for every method.
- [ ] A plot of Unknown Recall against Known Acceptance Rate, with the three operating points marked.
- [ ] A short interpretation of the trade-off.
- [ ] A statement explaining why the team selected 95% as the primary comparison point.

### Additional analysis — Basic Activities vs Postural Transitions

This is a required analysis supporting RQ3. Use the 12 LOCO runs:

- In six runs, a basic activity is the unknown class.
- In six runs, a postural transition is the unknown class.

Tasks:

- [ ] Calculate unknown-rejection metrics separately for basic and transition unknown classes.
- [ ] Macro-average across the six classes in each group so that large classes do not dominate.
- [ ] Identify which withheld activities are most often accepted incorrectly as known.
- [ ] Inspect which known class each unknown activity is most often confused with.
- [ ] Explain whether transitions appear harder to reject and support the statement with actual results.

---

## 9. Evaluation Metrics and Definitions

Do not report Accuracy alone. Use the following definitions consistently.

| Metric                                      | Definition / purpose                                                                                                   |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Known Acceptance Rate                       | Fraction of true known test samples predicted as one of the 11 known labels.                                           |
| Unknown Recall                              | Fraction of true unknown test samples correctly predicted as `Unknown`.                                                |
| Known Macro-F1                              | Macro-F1 over the 11 known labels. A known sample rejected as `Unknown` must count as a classification error.          |
| Overall Open-Set Macro-F1                   | Macro-F1 over the 11 known labels plus the `Unknown` output.                                                           |
| AUROC                                       | Measures separation between known and unknown samples using the continuous novelty score.                              |
| Per-class Recall                            | Shows which known activities or withheld activities are difficult.                                                     |
| Confusion Matrix                            | Shows the known-class confusions and unknown false acceptances.                                                        |
| Runtime                                     | Report training time and prediction time separately.                                                                   |

For every metric, state whether it is calculated per LOCO run, macro-averaged over the 12 runs, or pooled across test samples. Prefer the macro-average across LOCO classes for the main unknown-detection comparison.

---

## 10. Shared Code and Repository Structure

Use one common protocol and separate method folders. Suggested structure:

```text
open-set-har/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── project.yaml
├── data/
│   ├── raw/
│   │   └── HAPT/                 # downloaded data; do not commit
│   ├── processed/                # optional cached data; do not commit
│   └── preprocessed/3-fold/       # optional Route B fold audit files; do not commit
├── src/
│   ├── common/
│   │   ├── load_data.py
│   │   ├── validate_data.py
│   │   ├── splits.py
│   │   ├── preprocessing.py
│   │   ├── calibration.py
│   │   ├── metrics.py
│   │   └── save_results.py
│   ├── logistic_regression/
│   │   └── run_loco.py
│   ├── pooled_knn_lr/            # kNN novelty detection and multinomial LR
│   │   └── route_b_pooled_knn_lr_best.ipynb  # includes gate and LR functions
│   ├── one_class_svm/
│   │   └── run_loco.py
│   └── analysis/
│       ├── aggregate_results.py
│       ├── error_analysis.py
│       └── make_figures.py
├── tests/
│   ├── test_data_loading.py
│   ├── test_splits.py
│   └── test_metrics.py
├── results/
│   ├── logistic_regression/
│   ├── pooled_knn_lr/            # kNN novelty detection + LR results
│   ├── one_class_svm/
│   └── combined/
├── figures/
├── report/
│   ├── report_source.md
│   └── final_report.pdf
├── presentation/
│   ├── final_slides.pptx
│   └── final_slides.pdf
└── docs/
    ├── ai_use_statement.md
    └── individual_contributions.md
```

### Shared code TODO list

- [ ] Implement one data loader used by all three routes.
- [ ] Implement one activity-label mapping.
- [ ] Implement one official train/test subject-split loader.
- [ ] Implement one LOCO fold generator.
- [ ] Implement one subject-grouped validation generator.
- [ ] Implement common preprocessing helpers that fit only on the training fold.
- [ ] Implement common metric functions.
- [ ] Implement a common prediction-file schema.
- [ ] Implement a common result-file naming convention.
- [ ] Add tests for row alignment, subject separation, and label mapping.
- [ ] Ensure the three routes can be run independently after the common utilities are ready.

### Standard result schema

Every route must save a CSV with at least these columns:

```text
method
unknown_class_id
unknown_class_name
target_known_acceptance
known_acceptance_rate
known_frr
unknown_recall
unknown_far
known_macro_f1
overall_open_set_macro_f1
unknown_auroc
train_time_seconds
predict_time_seconds
random_seed
```

Also save per-sample predictions with:

```text
method
target_known_acceptance
subject_id
true_activity_id
true_activity_name
evaluation_label
predicted_label
novelty_score
rejection_threshold
was_rejected
unknown_class_id
```

The exact column names may be extended, but do not use different meanings or incompatible names across methods. Route B also saves `test_row_index` (zero-based official Test row) and `unknown_class_name`. For the supplied Route B Notebook, derive the missing `known_frr` and `unknown_far` columns before aggregation as described in Section 6.4; the shared schema itself is unchanged.

---

## 11. Work Package D — Cross-Route Results Integration and Comparative Analysis

**Lead:** `[Name — recommended: pooled kNN owner]`  
**Contributors:** All three method owners

The lead owns the integration process. Each method owner remains responsible for verifying their own numbers and explaining their own results.

### TODO list

- [ ] Confirm that all three method folders contain results for all 12 LOCO runs.
- [ ] Check that all methods used the same official subject split and the same LOCO class IDs.
- [ ] Check that no method used the withheld class during training or threshold calibration.
- [ ] Check that each method used the same primary 95% known-acceptance target.
- [ ] Check that all three result files follow the shared schema.
- [ ] Check for missing values, duplicate runs, and inconsistent class names. Use `(method, unknown_class_id, target_known_acceptance)` as the metrics key.
- [ ] Confirm Route B uses one frozen gate and one LR pipeline in each LOCO across all calibration targets.
- [ ] Load the three `loco_metrics.csv` files.
- [ ] Calculate mean and standard deviation across the 12 LOCO runs for each primary metric.
- [ ] Create one main comparison table for Experiment 1.
- [ ] Create one threshold-sensitivity table for Experiment 2.
- [ ] Create a comparison plot for Known Acceptance Rate, Unknown Recall, and Overall Open-Set Macro-F1.
- [ ] Create the Unknown Recall vs Known Acceptance Rate trade-off plot.
- [ ] Compare basic-activity unknown folds with transition-activity unknown folds.
- [ ] Identify the easiest and hardest activities to reject as unknown.
- [ ] Inspect representative false acceptances: which unknown activity was classified as which known activity?
- [ ] Inspect representative false rejections: which known activities were incorrectly rejected as unknown?
- [ ] Check whether a method appears strong only because it rejects too many known samples.
- [ ] Compare training and prediction runtime.
- [ ] Ask each method owner to verify the integrated figures and tables against their saved outputs.
- [ ] Write the cross-method Results and Discussion subsection.
- [ ] Write a concise answer to RQ1, RQ2, and RQ3, supported by the actual results.
- [ ] Record at least one failure case or limitation for each method.
- [ ] Save the combined tables to `results/combined/`.
- [ ] Save the final comparison figures to `figures/`.

### Required combined outputs

```text
results/combined/
├── method_comparison.csv
├── threshold_sensitivity.csv
├── basic_vs_transition.csv
├── per_unknown_class.csv
└── analysis_summary.md

figures/
├── method_comparison.png
├── threshold_tradeoff.png
├── basic_vs_transition_unknown_recall.png
├── unknown_class_recall.png
└── representative_confusion_matrix.png
```

**Quality rule:** Never type a result into a table or slide unless it can be traced to a saved CSV, notebook output, or script output.

---

## 12. Work Package E — Presentation and Final Deliverables Assembly

**Lead:** `[Name — recommended: Logistic Regression owner]`  
**Contributors:** All three method owners

The lead coordinates assembly and consistency. Each technical owner supplies their own method description, results, figures, and interpretation.

### 12.1 Final report TODO list

Use this structure:

1. **Introduction and Problem Definition**
   - [ ] Explain human activity recognition and why unknown activity rejection matters.
   - [ ] State the main research question.
   - [ ] Explain the 11-known + 1-unknown setup.
   - [ ] State that the project uses 12 LOCO runs and unseen test subjects.
   - [ ] Explain the material change from the earlier closed-set activity-classification proposal to the current HAPT open-set recognition study, and why the revised question is better matched to the investigation.
   - [ ] List RQ1, RQ2, and RQ3.

2. **Dataset and Exploratory Analysis**
   - [ ] Describe HAPT and cite the UCI dataset.
   - [ ] Describe the 30 subjects, 12 activities, 561 features, sensor source, and official participant split.
   - [ ] Include the class-distribution figure.
   - [ ] Explain the imbalance and the presence of six postural transitions.
   - [ ] State what the dataset cannot establish.

3. **Evaluation Protocol and Leakage Prevention**
   - [ ] Explain the official subject-independent train/test split.
   - [ ] Explain the 3-fold group validation on training subjects.
   - [ ] Explain the 12 LOCO runs.
   - [ ] Explain how thresholds are selected using known validation samples only.
   - [ ] Confirm that test subjects and withheld-class test samples are not used for model selection.
   - [ ] Explain fold-fitted preprocessing.

4. **Methods**
   - [ ] Describe the majority-class naive baseline.
   - [ ] Describe Logistic Regression + Probability Threshold.
   - [ ] Describe the improved pooled kNN novelty score and multinomial LR for accepted samples.
   - [ ] Describe the 11 One-Class SVM detectors and the multi-acceptance rule.
   - [ ] Include the closed-set Logistic Regression no-rejection baseline.
   - [ ] Explain why each method is suitable and identify its assumptions.

5. **Experimental Design**
   - [ ] Describe Experiment 1 and the fixed comparison protocol.
   - [ ] Describe Experiment 2 and the 90%, 95%, and 98% operating points.
   - [ ] Explain the end-to-end route comparison and how the threshold sensitivity experiment changes each route's acceptance decision.

6. **Results and Analysis**
   - [ ] Include the combined method comparison table (two baselines and three open-set routes).
   - [ ] Include threshold sensitivity results.
   - [ ] Include basic-versus-transition unknown analysis.
   - [ ] Include confusion matrices or representative error cases.
   - [ ] Interpret results rather than only listing scores.
   - [ ] Explain trade-offs and unexpected results.

7. **Limitations and Responsible Use**
   - [ ] Discuss the limited set of 12 activities.
   - [ ] Discuss the limited number of participants and the waist-mounted smartphone setting.
   - [ ] Discuss high-dimensional distance and One-Class SVM limitations.
   - [ ] Discuss possible overconfidence in Logistic Regression.
   - [ ] Explain that success on one withheld HAPT class does not guarantee rejection of arbitrary real-world activities.
   - [ ] Avoid unsupported deployment or medical claims.

8. **Conclusion**
   - [ ] Answer the research questions directly.
   - [ ] State which method is strongest under which metric or operating point.
   - [ ] State the main failure pattern.
   - [ ] Suggest one realistic future improvement.

9. **References, AI Use, and Reproducibility**
   - [ ] Include complete dataset and method references.
   - [ ] Include the AI-use statement.
   - [ ] Include the individual contribution table.
   - [ ] Include environment, dependencies, seeds, data instructions, and run order.

### 12.2 Presentation TODO list

The course presentation slot is **10 minutes: 7 minutes of presentation plus 3 minutes of Q&A**. Confirm the assigned date and logistics on Canvas.

Suggested 7-minute slide plan:

| Slide | Content                                                            | Suggested time |
| ----- | ------------------------------------------------------------------ | -------------: |
| 1     | Problem, motivation, and research question                         |         35 sec |
| 2     | HAPT dataset and 12 activity classes                               |         45 sec |
| 3     | 11-known + 1-unknown protocol and 12 LOCO runs                     |         60 sec |
| 4     | Three routes: LR, pooled kNN + LR, 11 × OCSVM                          |         90 sec |
| 5     | Experiment 1: method comparison                                    |         90 sec |
| 6     | Experiment 2: threshold trade-off and basic-vs-transition findings |         70 sec |
| 7     | Error analysis, limitations, and conclusion                        |         50 sec |

- [ ] Use actual figures generated from saved results.
- [ ] Keep labels, axes, legends, and metric definitions readable.
- [ ] Put the same metric definitions in the report and slides.
- [ ] Do not show expected or fabricated results.
- [ ] Add a short contribution slide or contribution statement if appropriate.
- [ ] Rehearse to finish within 7 minutes.
- [ ] Prepare for 3 minutes of questions.
- [ ] Ensure every member can explain the full pipeline and the other two methods.

### 12.3 Other final deliverables

- [ ] `README.md` — environment, data access, method overview, execution order, and reproduction instructions.
- [ ] `requirements.txt` — dependencies and tested versions.
- [ ] Source code and/or notebooks in a clear run order.
- [ ] Saved key outputs and figures; remove unnecessary large intermediate files.
- [ ] `report/final_report.pdf` — one readable PDF report with numbered tables, figures, and complete references.
- [ ] `presentation/final_slides.pptx` and/or PDF, as required by the instructor.
- [ ] `docs/ai_use_statement.md`.
- [ ] `docs/individual_contributions.md`.
- [ ] A final verification that all reported numbers match saved outputs.

### 12.4 AI-use statement checklist

The course allows generative AI assistance, but the statement must be truthful and specific.

- [ ] List each AI tool actually used.
- [ ] State which tasks it assisted with (for example, brainstorming, coding, debugging, language editing, or figure suggestions).
- [ ] State how the team verified generated code.
- [ ] State how the team verified reported numbers, citations, and conclusions.
- [ ] Do not claim that AI-generated code or analysis was verified unless it was actually run and checked.
- [ ] Do not include private or restricted data in external AI services.

Suggested template to complete truthfully:

```text
AI-use statement:
We used [tool name(s)] to assist with [specific tasks].
The team reviewed and edited the generated material.
We verified code by [tests / reruns / manual checks], verified numerical results
against [saved outputs], and checked references against [source pages].
All final methodological decisions and interpretations were reviewed by the team.
```

### 12.5 Individual contribution table

Complete this using actual evidence, not estimated percentages alone.

| Member     | Technical route and artifact         | Analysis/report contribution | Additional work package                 | Evidence                       |
| ---------- | ------------------------------------ | ---------------------------- | --------------------------------------- | ------------------------------ |
| `[Name A]` | Logistic Regression code and outputs | LR method/results section    | Presentation and deliverables assembly  | Commits, scripts, result files |
| `[Name B]` | Pooled kNN + LR code and outputs     | Route B method/results       | Cross-route results integration         | Commits, scripts, result files |
| `[Name C]` | 11 × One-Class SVM code and outputs  | OCSVM method/results section | Full-project review and Q&A preparation | Commits, scripts, result files |

All three members should review the final table and confirm that it accurately reflects their work.

---

## 13. Reproducibility and Run Order

### 13.1 Environment

Use Python 3.10 or later. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create `requirements.txt` with the libraries actually used. The likely minimum set is:

```text
numpy
pandas
scikit-learn
scipy
matplotlib
matplotlib-inline
seaborn
joblib
jupyter
PyYAML
threadpoolctl
torch
```

After the project runs successfully, record tested versions (for example, with `pip freeze`) so the results can be reproduced.

### 13.2 Run order

The following commands define the intended execution order. Implement the corresponding Python modules before relying on the commands.

```bash
# 1. Validate the official HAPT files
python -m src.common.validate_data --data-dir data/raw/HAPT

# 2. Generate dataset exploration outputs
python -m src.common.eda --data-dir data/raw/HAPT

# 3. Run the Logistic Regression route
python -m src.logistic_regression.run_loco --config configs/project.yaml

# 4. Run src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb top to bottom in the ece4450j kernel

# 5. Run the 11 x One-Class SVM route
python -m src.one_class_svm.run_loco --config configs/project.yaml

# 6. Aggregate the three routes
python -m src.analysis.aggregate_results --results-dir results

# 7. Generate final figures and error-analysis outputs
python -m src.analysis.make_figures --results-dir results --figures-dir figures
python -m src.analysis.error_analysis --results-dir results
```

If the team uses notebooks instead of command-line scripts, provide the exact notebook run order and ensure that a clean kernel can execute every notebook from top to bottom.

### 13.3 Reproduction checklist

- [ ] A new team member can install the environment using the README.
- [ ] The dataset can be obtained using the stated instructions.
- [ ] The data-validation script completes successfully.
- [ ] The three method routes can run independently.
- [ ] The combined analysis can be regenerated from the saved route outputs.
- [ ] The final figures can be regenerated.
- [ ] The random seed and all important settings are saved.
- [ ] Reported numbers match the saved CSV files.
- [ ] No new method, hyperparameter, or threshold was selected using Test during the documented rerun. Disclose prior Test inspection for Route B and report its reused-split results as exploratory.

---

## 14. Important Methodological Risks and How to Avoid Them

- **Do not confuse open-set recognition with ordinary 12-class classification.** In each LOCO run, the model is trained on 11 classes and must reject the withheld class.
- **Do not train on the withheld class.** Remove it from every training and validation fold in that LOCO run.
- **Do not use the final test set to select thresholds.** Thresholds come from known out-of-fold validation samples from the 21 training subjects. Route B uses Train-only proxy unknowns for neighbor selection, but earlier development inspected official Test; a clean rerun on that split is not an independent confirmatory evaluation.
- **Do not randomly split overlapping windows.** Keep the official subject-independent split.
- **Audit pooled neighborhood coverage.** Rare transitions can have sparse reference support. Check their known acceptance by activity and report overlap between similar movements.
- **Do not compare raw One-Class SVM decision scores without normalization.** Scores from different class-specific models may have different scales.
- **Do not claim that a high Logistic Regression probability proves a sample is known.** The model has only learned the 11 known classes and may be overconfident on an unknown class.
- **Do not report only Accuracy.** Known Acceptance Rate, Unknown Recall, Macro-F1, and error analysis are essential.
- **Do not hide poor results.** A method that rejects unknowns well but rejects too many known samples has a real trade-off that must be reported.
- **Do not fabricate expected results.** All tables and figures must be generated from actual saved outputs.
- **Do not claim arbitrary open-world recognition.** The evaluation only covers the 12 HAPT classes under the stated participant split.

---

## 15. Final Project Completion Checklist

### Research design

- [ ] Research question and three sub-questions are finalized.
- [ ] The team has approved the 11-known + 1-unknown protocol.
- [ ] The final report explains the justified change from the earlier proposal to the open-set HAPT study.
- [ ] The 12 LOCO runs are implemented.
- [ ] The official subject-independent split is preserved.
- [ ] The two controlled experiments are implemented.

### Data and shared pipeline

- [ ] HAPT data are downloaded and validated.
- [ ] Class labels and subject IDs are correct.
- [ ] Grouped validation has no subject overlap.
- [ ] Preprocessing is fitted only on training folds.
- [ ] Shared metrics and output schema are tested.

### Three method routes

- [ ] Logistic Regression route completes all 12 LOCO runs.
- [ ] Pooled kNN + LR completes all 12 LOCO runs with the three OOF-calibrated thresholds.
- [ ] One-Class SVM route completes all 12 LOCO runs.
- [ ] Each route saves configuration, thresholds, predictions, metrics, and runtime.
- [ ] Each route owner has written a method explanation and error analysis.

### Experiments and analysis

- [ ] Experiment 1 comparison table and figures are complete.
- [ ] Experiment 2 threshold-sensitivity table and figures are complete.
- [ ] Basic-versus-transition analysis is complete.
- [ ] Representative false acceptances and false rejections are inspected.
- [ ] Every conclusion is supported by a saved result.

### Final materials

- [ ] Final report PDF is complete.
- [ ] Presentation is complete and rehearsed.
- [ ] README and requirements are accurate.
- [ ] Code/notebooks run in the documented order.
- [ ] AI-use statement is complete and truthful.
- [ ] Individual contribution table is complete and evidence-based.
- [ ] All members have reviewed the final materials.
- [ ] Final numbers have been checked against saved outputs.
- [ ] No unnecessary large files are included in the submission.

---

## 16. Schedule and Submission Dates

According to the Fall 2026 project brief:

| Deliverable                           | Date                                                        |
| ------------------------------------- | ----------------------------------------------------------- |
| Presentation                          | December 15 or 17, 2026 — confirm the team's slot on Canvas |
| Final Report and supporting materials | December 20, 2026                                           |

Suggested order of work:

1. Freeze the shared protocol and validate the data.
2. Implement the three independent routes in parallel.
3. Run all 12 LOCO folds and save outputs.
4. Complete the threshold-sensitivity experiment.
5. Integrate the results and complete error analysis.
6. Assemble and rehearse the presentation.
7. Finish the report, README, dependencies, AI-use statement, and contribution table.
8. Run the final reproducibility and submission checks.

If the presentation is on December 15, prioritize a stable end-to-end run and verified core results over optional model extensions. Do not add a new method at the expense of completing and checking the three agreed routes.

---

## 17. References

1. Reyes-Ortiz, J., Anguita, D., Oneto, L., & Parra, X. (2015). _Smartphone-Based Recognition of Human Activities and Postural Transitions_ [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C54G7M>.
2. UCI Machine Learning Repository. _Smartphone-Based Recognition of Human Activities and Postural Transitions_. <https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions>.
3. Scikit-learn documentation: Logistic Regression, Nearest Neighbors, One-Class SVM, StratifiedGroupKFold, and evaluation metrics. <https://scikit-learn.org/stable/>.

---

## 18. Definition of Done

The project is complete only when all of the following are true:

1. All three method owners have independently implemented and run their assigned route.
2. Every method has been evaluated on all 12 LOCO folds using the same subject-independent protocol.
3. The two controlled experiments and the basic-versus-transition analysis have real, saved results.
4. The integrated comparison is traceable to the three method output folders.
5. The report, presentation, README, code, dependencies, AI-use statement, and contribution table are complete.
6. A clean rerun reproduces the key tables and figures.
7. Every member can explain the complete project, including the methods they did not implement.

**The goal is not simply to obtain the highest score. The goal is to show, with a fair and reproducible experiment, when each method recognizes known activities, when it rejects an unseen activity, and what its limitations are.**
