# Part C Final Experimental Analysis

## Technical Route C --- 11 × One-Class SVM for Open-Set Human Activity Recognition

**Project:** Open-Set Human Activity Recognition Across Unseen Users\
**Dataset:** UCI Smartphone-Based Recognition of Human Activities and
Postural Transitions (HAPT)\
**Scope:** Part C / Technical Route C only\
**Primary operating point:** 95% target known acceptance\
**Status:** Baseline and optimized evaluation frozen; Baseline OCSVM
retained as the final Route C model\
**Prepared for:** Team comparison, final report writing, and
presentation preparation

------------------------------------------------------------------------

## Executive Summary

Part C evaluates an ensemble of 11 class-specific One-Class SVM (OCSVM)
detectors for open-set human activity recognition. In each
Leave-One-Class-Out (LOCO) run, one HAPT activity is completely withheld
from model fitting and validation. The remaining 11 activities are
treated as known classes. At test time, the model must classify known
activities and reject the withheld activity as `Unknown`. The experiment
is repeated for all 12 HAPT activities and uses the official
participant-independent split: 21 training subjects and 9 previously
unseen test subjects.

The baseline OCSVM configuration is:

-   RBF kernel;
-   `nu = 0.05`;
-   `gamma = "scale"`;
-   11 class-specific detectors per LOCO run;
-   class-specific score normalization using out-of-fold (OOF)
    validation medians and IQRs;
-   thresholds calibrated from known OOF novelty scores at 90%, 95%, and
    98% target known acceptance.

At the primary 95% operating point, the baseline achieved:

  Metric                            Baseline result
  ------------------------------- -----------------
  Actual Known Acceptance Rate           **96.50%**
  Known False Rejection Rate              **3.50%**
  Unknown Recall                         **16.00%**
  Unknown False Acceptance Rate          **84.00%**
  Known Macro-F1                         **0.7246**
  Overall Open-Set Macro-F1              **0.6513**
  Unknown-vs-Known AUROC                 **0.7040**

The baseline revealed strongly class-dependent unknown rejection.
`Laying` was rejected very effectively (96.70% Unknown Recall), whereas
`Walking-Upstairs` (0.42%), `Walking` (2.62%), and `Lie-To-Sit` (0.00%)
were rarely rejected. The Basic-versus-Transition comparison is not
conclusive from the group means alone: the Basic mean is strongly
influenced by the unusually high `Laying` result, while transition
classes have much smaller test sample counts.

A training-only optimization experiment (Step 6A) compared five
`(nu, gamma multiplier)` settings and two score aggregation rules. Its
selected configuration was `nu = 0.05`, `gamma_multiplier = 0.5`, and
`aggregation = max`. It increased macro pseudo-unknown Recall from
17.30% to 18.32% in internal validation, but reduced internal AUROC from
0.6682 to 0.6586.

The frozen configuration was then evaluated on the official test
subjects in Step 6B. At the 95% operating point, Unknown Recall
decreased from 16.00% to 15.61%, AUROC decreased from 0.7040 to 0.6834,
Known Macro-F1 decreased from 0.7246 to 0.6729, and Overall Open-Set
Macro-F1 decreased from 0.6513 to 0.6048. The optimized configuration
therefore did **not** demonstrate a general improvement on the official
test evaluation.

**Final Route C decision:** retain the original Baseline OCSVM
(`nu=0.05`, `gamma="scale"`, `max` aggregation) as the primary Route C
model. Preserve the optimized model and its results as a completed
negative optimization result; do not overwrite or discard them.

**Scope warning:** this document evaluates Technical Route C only. It
does not establish whether OCSVM is better or worse than Logistic
Regression or NCC. The project's overall RQ1 conclusion must wait until
all three technical routes have been checked and compared under the
shared README protocol.

------------------------------------------------------------------------

## 1. Project Objective and Alignment with the Team README

### 1.1 Overall project question

The team project asks:

> Can a machine learning model recognize activities it has learned while
> rejecting an activity class that was completely withheld during
> training, when evaluated on previously unseen users?

This is an open-set recognition problem rather than ordinary closed-set
12-class classification.

For each LOCO run:

1.  One of the 12 HAPT activity classes is designated as the unknown
    class.
2.  All training and validation samples belonging to that class are
    excluded from fitting and threshold calibration.
3.  The other 11 activities are treated as known classes.
4.  At test time, the system must assign a known label to a known
    activity or output `Unknown` for the withheld activity.

The withheld activity is one of the original HAPT activities. It is not
an additional thirteenth activity.

### 1.2 Dataset and fixed evaluation context

The team README describes HAPT as containing 10,929 activity windows
from 30 volunteers. Each window has 561 time- and frequency-domain
features derived from waist-mounted smartphone accelerometer and
gyroscope signals. The sensor sampling rate is 50 Hz; windows are 2.56
seconds long with 50% overlap.

The actual Part C preflight output confirms:

  Item                               Part C run
  -------------------------------- ------------
  Training windows                        7,767
  Test windows                            3,162
  Training subjects                          21
  Held-out test subjects                      9
  Feature dimensions                        561
  Activity classes                           12
  LOCO tasks                                 12
  Subject-grouped folds per LOCO              3
  Random seed                                42

The notebook uses the project's existing `data/preprocessed/3-fold/`
partitions. It does not regenerate the split. The test subjects are
disjoint from the training subjects.

### 1.3 Research-question coverage

  ---------------------------------------------------------------------
  Project research question          Contribution from Part C
  ---------------------------------- ----------------------------------
  **RQ1 --- Method comparison**      Provides one of the four open-set
                                     method variants to be compared
                                     with Logistic Regression and NCC.
                                     Part C alone cannot answer which
                                     method is best overall.

  **RQ2 --- Threshold trade-off**    Directly evaluates 90%, 95%, and
                                     98% target known-acceptance
                                     operating points.

  **RQ3 --- Basic vs Transition**    Compares the rejection of six
                                     Basic activities and six Postural
                                     Transition activities when each is
                                     withheld in turn.
  ---------------------------------------------------------------------

The team README requires a shared 95% primary operating point, 90% and
98% sensitivity points, 12 LOCO runs, subject-grouped validation, and
consistent metric definitions. Part C follows this structure.

### 1.4 Fixed protocol and model configuration

  Setting                            Baseline value
  ---------------------------------- ----------------------------------------------
  Method                             11 × One-Class SVM
  Kernel                             RBF
  `nu`                               0.05
  `gamma`                            `"scale"`
  Number of detectors per LOCO run   11
  Feature preprocessing              `StandardScaler`
  Scaler fitting                     Current fold's known training rows only
  Validation                         3-fold subject-grouped OOF
  Unknown classes                    Each of the 12 activities, once per LOCO run
  Acceptance targets                 0.90, 0.95, 0.98
  Primary target                     0.95
  Normalization epsilon              `1e-8`
  Random seed                        42

The 95% value is a **calibration target on known OOF validation
samples**. It is not a guarantee that exactly 95% of known samples will
be accepted on the independent test subjects. The actual test acceptance
rate must be reported separately.

------------------------------------------------------------------------

## 2. Method: 11 Class-Specific One-Class SVM Detectors

### 2.1 Why 11 separate detectors?

A conventional multiclass classifier learns to assign every input to one
of its known classes. It does not inherently have a reliable mechanism
for saying that an input belongs to none of them.

Part C instead trains one One-Class SVM for each known activity. Each
detector models the region occupied by its own class. At test time, all
11 detectors score the input. The system rejects a sample if the
combined novelty score exceeds the calibrated threshold. Otherwise, it
assigns the sample to the known class with the strongest normalized
detector score.

These are 11 class-specific novelty detectors, not 11 ordinary
multiclass SVM classifiers.

### 2.2 Fold-fitted preprocessing and OOF scores

For a given LOCO run:

1.  Remove the withheld activity from all training and validation
    partitions.
2.  Fit `StandardScaler` on the current fold's known training rows only.
3.  Transform that fold's training and validation rows using the fitted
    scaler.
4.  Fit one RBF One-Class SVM for each of the 11 known classes, using
    only samples from that detector's own class.
5.  Score every validation sample with all 11 detectors.
6.  Repeat across the three subject-grouped folds to obtain OOF scores
    for known training samples.

The validation score for a training sample is therefore produced by
models and a scaler that did not fit on that sample's subject fold.

### 2.3 Class-specific score normalization

Raw decision scores from different One-Class SVM models may have
different scales. They should not be compared directly.

For detector (c), calculate the median and interquartile range (IQR)
using OOF validation scores from samples whose true class is (c):

\[ z_c(x)= `\frac{s_c(x)-\operatorname{median}_c}`{=tex}
{`\operatorname{IQR}`{=tex}\_c+`\epsilon`{=tex}} \]

where:

-   (s_c(x)) is the decision score from detector (c);
-   (`\operatorname{median}`{=tex}\_c) and
    (`\operatorname{IQR}`{=tex}\_c) are calculated from known OOF
    validation samples of class (c);
-   (`\epsilon=10`{=tex}\^{-8}) prevents division by zero.

The combined novelty score is:

\[ u(x)=-`\max`{=tex}\_{c `\in`{=tex}`\mathcal{K}`{=tex}} z_c(x) \]

where (`\mathcal{K}`{=tex}) is the set of 11 known classes.

A larger (u(x)) means that the sample is less compatible with all
known-class detectors and is therefore more likely to be unknown.

### 2.4 Threshold and class-assignment rule

For target known acceptance (q), the rejection threshold is the
(q)-quantile of known OOF novelty scores:

\[ t_q = Q_q`\left`{=tex}({u(x_i): x_i
`\text{ is a known OOF sample}`{=tex}}`\right`{=tex}) \]

The test-time decision is:

``` text
if novelty_score > threshold:
    prediction = "Unknown"
else:
    prediction = known class with the largest normalized decision score
```

The native `OneClassSVM.predict()` label is not used as the final
rejection rule. Rejection is determined by the shared OOF-calibrated
novelty threshold.

### 2.5 Evaluation metrics

The team README requires more than ordinary accuracy. Part C uses:

  -------------------------------------------------------------------------
  Metric                        Meaning
  ----------------------------- -------------------------------------------
  Known Acceptance Rate         Fraction of true known test samples
                                assigned one of the 11 known labels.

  Known FRR                     Fraction of true known test samples
                                rejected as `Unknown`; equals
                                (1-`\text{Known Acceptance Rate}`{=tex}).

  Unknown Recall                Fraction of true withheld-class test
                                samples correctly rejected as `Unknown`.

  Unknown FAR                   Fraction of true withheld-class test
                                samples incorrectly assigned a known label;
                                equals (1-`\text{Unknown Recall}`{=tex}).

  Known Macro-F1                Macro-F1 over the 11 known labels. A known
                                sample rejected as `Unknown` counts as a
                                classification error.

  Overall Open-Set Macro-F1     Macro-F1 over the 11 known labels plus the
                                `Unknown` output.

  Unknown AUROC                 Ranking-based separation of known and
                                unknown samples using continuous novelty
                                scores.

  Runtime                       Training and prediction time, reported
                                separately.
  -------------------------------------------------------------------------

Unless stated otherwise, the headline values below are means across the
12 LOCO runs. For unknown detection, this gives each withheld activity
one contribution to the macro-average, regardless of its test sample
count. Standard deviations are across the 12 LOCO results.

------------------------------------------------------------------------

## 3. Step-by-Step Experimental Record

## Step 0 --- Environment Setup and Raw-Data Preflight

### Initial purpose

Before running any model, establish that the notebook is using the
intended project, data files, configuration, and software environment.
This prevents downstream model results from being produced from
mismatched labels, malformed arrays, missing features, or an incorrect
train/test split.

### What was done

-   Located the project root using the project configuration and raw
    HAPT directory.
-   Loaded `configs/project.yaml`.
-   Loaded the official HAPT training and test feature matrices, labels,
    subject IDs, and activity-name mapping.
-   Checked that both feature matrices contain 561 columns.
-   Checked that feature, label, and subject-ID row counts align.
-   Checked for non-finite feature values.
-   Checked that the configured 12 activity IDs are present.
-   Checked that the official split contains 21 training subjects and 9
    test subjects.
-   Checked that training and test subject IDs do not overlap.
-   Loaded the existing precomputed three-fold split directory.

### Result

**Status: PASSED**

  Check                        Result
  ---------------------------- --------------------------------------
  Training windows             7,767
  Test windows                 3,162
  Training subjects            21
  Test subjects                9
  Features                     561
  Activity IDs                 All 12 present
  Train/test subject overlap   None detected
  Non-finite feature values    None detected by the notebook checks

### Interpretation

The dataset and project configuration were suitable for the planned Part
C run. No row-level random split was introduced. The official
participant-independent split was retained.

------------------------------------------------------------------------

## Step 1 --- Audit the Existing 3-Fold LOCO Splits

### Initial purpose

The purpose of Step 1 was to verify that the precomputed validation
partitions satisfy the open-set and subject-independent protocol before
fitting any One-Class SVM.

A valid model result would be misleading if the withheld class leaked
into training, if a subject appeared in both sides of a fold, or if some
known training samples were missing from OOF validation.

### What was done

The notebook audited the existing `row_index_train.txt` and
`row_index_val.txt` files. These zero-based indices map each precomputed
partition back to the original official HAPT training arrays.

For every one of the 12 LOCO tasks, the audit checked:

1.  The corresponding LOCO directory exists.
2.  Exactly three fold directories exist.
3.  The withheld activity is absent from both training and validation
    labels.
4.  Training and validation subjects do not overlap within a fold.
5.  Saved row indices, labels, and subject IDs match the official
    training arrays.
6.  Every known training row appears in validation exactly once across
    the three folds.
7.  No withheld-class row receives an OOF validation score.

### Result

**Status: PASSED**

-   12 LOCO tasks were found.
-   3 folds were found for every LOCO task.
-   No withheld-class leakage was detected.
-   No subject overlap was detected within folds.
-   OOF validation coverage was complete: every known training row
    appeared exactly once per LOCO task.

### Interpretation

The existing folds were accepted for Part C. The notebook deliberately
reused the project's precomputed partitions rather than regenerating
them, preserving consistency with the shared team pipeline.

------------------------------------------------------------------------

## Step 2 --- Implement 11 Class-Specific One-Class SVMs and OOF Calibration

### Initial purpose

Step 2 implemented the actual Route C method and the leakage-safe score
calibration required to turn 11 class-specific detector scores into one
consistent unknown-rejection decision.

The main methodological issue is that raw scores from different
One-Class SVMs are not necessarily comparable. The implementation
therefore needs class-specific normalization and a single calibrated
novelty threshold.

### What was done

For every LOCO task:

1.  The withheld class was excluded from all fitting and calibration.
2.  A `StandardScaler` was fitted separately on each fold's known
    training rows.
3.  Eleven RBF One-Class SVMs were fitted, one per known class.
4.  Each model used only samples from its own class.
5.  Every validation sample was scored by all 11 detectors.
6.  OOF medians and IQRs were calculated separately for each detector,
    using only validation samples whose true class matched that
    detector.
7.  Detector scores were normalized using the class-specific OOF
    statistics.
8.  The combined novelty score was calculated as the negative maximum
    normalized detector score.
9.  The 90%, 95%, and 98% thresholds were calculated from known OOF
    novelty scores only.
10. The scaler and all 11 detectors were refitted using all available
    training-subject samples from the 11 known classes.
11. The final model was applied to the official test subjects only after
    calibration and final fitting were complete.

The implementation also records convergence warnings and saves the
thresholds and normalization statistics.

### Result

The model implementation and OOF calibration functions were created
successfully. The later full run completed all LOCO tasks without
convergence warnings.

### Interpretation

The implementation follows the core Route C principle: each known
activity has its own detector, while the rejection threshold is
calibrated using known OOF data. The withheld class is not used to fit a
detector, calculate normalization statistics, or select a threshold.

------------------------------------------------------------------------

## Step 3 --- Smoke Test: LOCO1-Walking Only

### Initial purpose

Before committing to the full 12-LOCO experiment, Step 3 tested one
complete LOCO run end to end. The purpose was to catch implementation
errors in model fitting, OOF calibration, threshold application,
prediction mapping, and output saving.

### What was done

The notebook ran LOCO1, in which `Walking` was withheld:

-   11 known-class One-Class SVMs were fitted.
-   All three thresholds were calibrated from known OOF novelty scores.
-   Final models were refitted on the full known training data.
-   The official test set was evaluated for this LOCO task.
-   Assertions checked that all three operating points were present and
    that every test sample from the withheld `Walking` class was mapped
    to the evaluation label `Unknown`.
-   Smoke-test outputs were saved separately under
    `results/one_class_svm_smoke_test/`.

### Result

The smoke test completed successfully and produced three metric rows,
one for each operating point.

At the primary 95% target:

  Metric                        LOCO1 --- Walking withheld
  --------------------------- ----------------------------
  Known Acceptance Rate                             96.02%
  Known FRR                                          3.98%
  Unknown Recall                                     2.62%
  Unknown FAR                                       97.38%
  Known Macro-F1                                    0.7037
  Overall Open-Set Macro-F1                         0.6160
  Unknown AUROC                                     0.6986
  Convergence warnings                                   0

### Interpretation

The smoke test established that the complete pipeline could run and save
the expected outputs. It also exposed an early performance
characteristic: `Walking` was difficult to reject as unknown. This was
not treated as a reason to change the model before the baseline run; the
fixed baseline configuration was carried into Step 4.

The smoke-test LOCO1 result is a pipeline check, not an additional
independent LOCO task. LOCO1 is included once in the full 12-LOCO
baseline summary.

------------------------------------------------------------------------

## Step 4 --- Full 12-LOCO Baseline Experiment

### Initial purpose

Step 4 measured the baseline OCSVM across every HAPT activity as the
withheld class. This was necessary to avoid drawing conclusions from a
single easy or difficult unknown activity.

It also generated the full set of operating-point results required for
the project's threshold-sensitivity experiment.

### What was done

-   Enabled the full experiment after the LOCO1 smoke test passed.
-   Ran all 12 LOCO tasks.
-   Evaluated each task at 90%, 95%, and 98% target known acceptance.
-   Used the precomputed subject-grouped folds and OOF calibration.
-   Saved metrics, per-class results, predictions, thresholds,
    normalization statistics, configuration, and warning records.
-   Used resumable execution so completed LOCO runs could be skipped
    rather than duplicated.

### Execution result

**Status: 12/12 LOCO tasks completed**

  Output                        Result
  --------------------------- --------
  LOCO metric rows                  36
  Per-class metric rows            432
  Prediction CSV files              12
  Rows per prediction CSV        9,486
  Operating points per LOCO          3
  Convergence warnings               0

Each prediction file contains the 3,162 official test windows evaluated
at all three operating points. The saved baseline prediction files were
checked: no missing values or duplicate records were found.

### Baseline threshold-sensitivity results

  -----------------------------------------------------------------------------------------
  Target known Actual Known   Known      Unknown   Unknown      Known      Overall    AUROC
  acceptance   Acceptance       FRR       Recall       FAR   Macro-F1     Open-Set
                                                                          Macro-F1
  ------------ ------------ ------- ------------ --------- ---------- ------------ --------
  90%          94.09%         5.91%   **20.92%**    79.08%     0.7258   **0.6562**   0.7040

  95%          96.50%         3.50%   **16.00%**    84.00%     0.7246   **0.6513**   0.7040

  98%          98.60%         1.40%   **11.03%**    88.97%     0.7196   **0.6422**   0.7040
  -----------------------------------------------------------------------------------------

*Values are means across the 12 LOCO runs. The AUROC is based on
continuous novelty scores and therefore does not change when only the
rejection threshold changes.*

### Interpretation

The baseline exhibits the expected threshold trade-off:

-   Raising the target known acceptance reduces the fraction of known
    samples rejected.
-   The same change makes the system more permissive, so more unknown
    samples are accepted as known.
-   Unknown Recall falls from 20.92% at the 90% target to 11.03% at the
    98% target.
-   Unknown FAR rises from 79.08% to 88.97%.

The 95% operating point is retained as the primary comparison because it
is the operating point specified in the team README. It is not selected
because it maximizes every metric.

The actual test Known Acceptance Rate is higher than the nominal target
at all three operating points. This is expected: the threshold is
calibrated on known OOF training-subject scores, while the reported rate
is measured on previously unseen test subjects.

------------------------------------------------------------------------

## Step 5 --- Aggregate Part C Results and Create Figures

### Initial purpose

Step 5 converted the raw LOCO outputs into report-ready summaries and
figures. Its purpose was to make the results interpretable at three
levels:

1.  overall threshold behaviour;
2.  differences between individual withheld activities;
3.  differences between Basic and Postural Transition activity groups.

All summary tables and figures were generated from saved CSV files
rather than manually entered result values.

### What was done

The analysis code generated:

-   `summary.csv`;
-   `per_unknown_class_primary.csv`;
-   `basic_vs_transition.csv`;
-   `basic_vs_transition_by_class.csv`;
-   `primary_error_analysis.csv`;
-   `false_acceptance_patterns.csv`;
-   `analysis_summary.md`;
-   four report figures.

The error-analysis output contains 9,151 primary-target error records.
The false-acceptance pattern summary contains 40 grouped records.

### Figure inventory and interpretation

  ------------------------------------------------------------------------------
  Figure                                     Content          Main use
  ------------------------------------------ ---------------- ------------------
  `threshold_tradeoff.png`                   Unknown Recall   Shows the
                                             against Known    operating-point
                                             FRR at 90%, 95%, trade-off.
                                             and 98%

  `unknown_far_by_target.png`                Per-LOCO Unknown Shows
                                             FAR              between-activity
                                             distributions at variation without
                                             each operating   symmetric error
                                             point            bars extending
                                                              outside the valid
                                                              0--1 range.

  `unknown_recall_by_class.png`              Unknown Recall   Identifies easy
                                             for each         and difficult
                                             withheld         unknown
                                             activity at the  activities.
                                             95% target, with
                                             test sample
                                             counts

  `basic_vs_transition_unknown_recall.png`   Individual class Shows within-group
                                             results with     variation and
                                             group mean and   prevents a two-bar
                                             median           summary from
                                                              hiding class-level
                                                              differences.
  ------------------------------------------------------------------------------

### Per-activity baseline results at the 95% target

  ------------------------------------------------------------------------
  Withheld activity    Group        Unknown test      Unknown  Unknown FAR
                                         samples       Recall
  -------------------- ------------ ------------ ------------ ------------
  Walking              Basic                 496        2.62%       97.38%

  Walking-Upstairs     Basic                 471        0.42%       99.58%

  Walking-Downstairs   Basic                 420       20.48%       79.52%

  Sitting              Basic                 508        5.12%       94.88%

  Standing             Basic                 556        6.12%       93.88%

  Laying               Basic                 545   **96.70%**        3.30%

  Stand-To-Sit         Transition             23        8.70%       91.30%

  Sit-To-Stand         Transition             10       10.00%       90.00%

  Sit-To-Lie           Transition             32        6.25%       93.75%

  Lie-To-Sit           Transition             25        0.00%      100.00%

  Stand-To-Lie         Transition             49       24.49%       75.51%

  Lie-To-Stand         Transition             27       11.11%       88.89%
  ------------------------------------------------------------------------

### Basic versus Transition

  -----------------------------------------------------------------------
  Group            Withheld classes       Mean Unknown     Median Unknown
                                                Recall             Recall
  -------------- ------------------ ------------------ ------------------
  Basic                           6         **21.91%**              5.62%

  Transition                      6         **10.09%**              9.35%
  -----------------------------------------------------------------------

The Basic mean excluding `Laying` is **6.95%**.

### Interpretation

The group means alone do not support the statement that Basic activities
are generally easier to reject. The Basic mean is dominated by `Laying`,
whose Unknown Recall is 96.70%. Once `Laying` is excluded, the Basic
mean falls to 6.95%.

The medians also tell a different story from the means: the Basic median
is 5.62%, compared with 9.35% for Transition. Thus, the typical
class-level Basic result is not better than the typical Transition
result under this summary.

There is an additional sample-size limitation. The six Basic withheld
classes have between 420 and 556 test samples each, whereas the six
Transition withheld classes have only 10 to 49. Transition class-level
Recall is therefore more sensitive to a small number of individual
predictions. The group comparison should be presented as descriptive
evidence, not as a definitive statistical proof that one group is
intrinsically easier.

### Main baseline findings

1.  `Laying` is a clear high-performing exception.
2.  `Walking`, `Walking-Upstairs`, `Sitting`, `Standing`, and
    `Lie-To-Sit` are difficult to reject.
3.  `Walking-Upstairs` has only 0.42% Unknown Recall.
4.  `Lie-To-Sit` has 0.00% Unknown Recall.
5.  The system has a substantial unknown false-acceptance problem at
    every operating point.

------------------------------------------------------------------------

## Step 6A --- Training-Only Pseudo-Unknown Optimization

### Initial purpose

After the baseline analysis, Step 6A was added to investigate whether
controlled changes to One-Class SVM hyperparameters or score aggregation
could improve unknown rejection without using the official test subjects
to select a configuration.

The optimization tested two factors:

-   One-Class SVM `nu` and the multiplier applied to the per-class
    `gamma="scale"` value;
-   aggregation of the 11 normalized detector scores using either `max`
    or `top2_mean`.

### What was done

Five model settings were evaluated:

  Configuration     `nu`   Gamma multiplier
  --------------- ------ ------------------
  Baseline          0.05                1.0
  Candidate 1       0.01                1.0
  Candidate 2       0.10                1.0
  Candidate 3       0.05                0.5
  Candidate 4       0.05                2.0

Each model setting was evaluated with two score aggregation rules:

-   `max`: the largest normalized known-class decision score;
-   `top2_mean`: the mean of the two largest normalized known-class
    decision scores.

The pseudo-unknown validation was constructed entirely within the 21
training subjects:

1.  Choose an outer withheld activity (U), corresponding to an existing
    LOCO context.
2.  Choose a different activity (P) as the pseudo-unknown class.
3.  Exclude both (U) and (P) from model fitting.
4.  Fit detectors for the remaining 10 known activities using
    subject-grouped folds.
5.  Calibrate thresholds using known OOF samples only.
6.  Evaluate (P) as pseudo-unknown.
7.  Repeat across all 12 outer contexts and all 11 eligible
    pseudo-unknown classes.

This creates (12 `\times 11`{=tex} = 132) outer/pseudo-unknown pairs per
model setting. Across five model settings, the notebook evaluated 660
pairs. Both aggregation metrics were calculated from the same fitted
scores, producing 1,320 saved result rows without doubling the
model-fitting workload.

### Selection rule

The primary selection metric was macro-average pseudo-unknown Recall at
the 95% known-acceptance target:

1.  Average each pseudo-unknown activity's result across its outer
    contexts.
2.  Macro-average across all 12 pseudo-unknown activities so each
    activity has equal weight.
3.  Use macro pseudo-unknown AUROC as the tie-breaker.

The official test set was not used in the numerical candidate-selection
procedure. The saved selection metadata records
`official_test_used_for_selection: false`.

### Execution result

**Status: 660/660 outer/pseudo-unknown pairs completed**

  Item                                   Result
  ------------------------------- -------------
  Model settings                              5
  Aggregation rules                           2
  Outer/pseudo-unknown pairs                660
  Saved aggregation result rows           1,320
  Runtime                           9.3 minutes
  Convergence warnings                        0

### Candidate comparison

  --------------------------------------------------------------------------------------
  Candidate            `nu`        Gamma Aggregation              Macro            Macro
                              multiplier                 pseudo-unknown   pseudo-unknown
                                                                 Recall            AUROC
  -------------- ---------- ------------ ------------- ---------------- ----------------
  **Selected**     **0.05**      **0.5** **max**             **18.32%**           0.6586

  Candidate            0.01          1.0 max                     17.58%       **0.6693**

  Candidate            0.01          1.0 top2_mean               17.43%           0.6654

  Candidate            0.05          0.5 top2_mean               17.42%           0.6592

  **Baseline**     **0.05**      **1.0** **max**             **17.30%**       **0.6682**

  Candidate            0.10          1.0 top2_mean               17.23%           0.6653

  Candidate            0.05          1.0 top2_mean               17.22%           0.6649

  Candidate            0.10          1.0 max                     17.13%           0.6673

  Candidate            0.05          2.0 top2_mean               16.70%           0.6664

  Candidate            0.05          2.0 max                     16.14%           0.6656
  --------------------------------------------------------------------------------------

The selected configuration is:

``` text
model_config_id = nu005_g05
nu = 0.05
gamma_multiplier = 0.5
score_aggregation = max
```

### Baseline versus selected configuration in internal validation

  ----------------------------------------------------------------------
  Metric                    Baseline          Selected            Change
                                         configuration
  ---------------- ----------------- ----------------- -----------------
  Macro                       17.30%        **18.32%**           **+1.02
  pseudo-unknown                                              percentage
  Recall                                                        points**

  Macro                   **0.6682**            0.6586           -0.0096
  pseudo-unknown
  AUROC

  Mean known                  94.99%            94.99%     Approximately
  acceptance                                                   unchanged

  Standard                    0.2304            0.2446         Increased
  deviation across
  pseudo-class
  mean Recall
  ----------------------------------------------------------------------

The selected configuration achieved the highest internal macro
pseudo-unknown Recall, but it did not improve AUROC. The spread of
Recall across pseudo-unknown classes also increased, suggesting that the
gain was not evenly distributed across activities.

At the pseudo-unknown class level, the selected configuration improved
Recall for 9 of the 12 activities and reduced it for 3. This is a useful
internal result, but it is not evidence that the configuration will
generalize to the official test subjects.

### Interpretation

Step 6A found a candidate with a modest internal Recall improvement.
However:

-   the gain was only 1.02 percentage points;
-   AUROC decreased;
-   class-to-class variability increased;
-   the `top2_mean` aggregation did not become the selected rule;
-   the original `max` aggregation was retained.

The result justified running the planned frozen-configuration
evaluation, not replacing the baseline immediately.

------------------------------------------------------------------------

## Step 6B --- One-Time Official-Test Evaluation of the Frozen Configuration

### Initial purpose

Step 6B was designed to test whether the candidate selected by
training-only pseudo-unknown validation would improve performance on the
official 9-subject test set.

The selected configuration was loaded from `selected_config.json`. Step
6B did not search for another configuration or change the selected
parameters.

### What was done

For each of the 12 LOCO tasks, Step 6B:

1.  Repeated the subject-grouped OOF calibration using the selected
    `nu`, gamma multiplier, and aggregation rule.
2.  Calculated class-specific normalization statistics and 90%, 95%, and
    98% thresholds from known OOF training-subject scores.
3.  Refit the 11 selected One-Class SVM detectors on all available
    training-subject samples from the 11 known classes.
4.  Applied the frozen scaler and models to the official test features.
5.  Saved predictions and metrics at all three operating points.
6.  Created paired baseline-versus-optimized result tables.

The original `results/one_class_svm/` baseline files were not
overwritten. Optimized outputs were saved under the
configuration-specific folder `nu005_g05__max/`.

### Execution and file-integrity result

**Status: 12/12 LOCO evaluations completed**

  Output                                Result
  ----------------------------------- --------
  Optimized LOCO metric rows                36
  Optimized per-class metric rows          432
  Optimized prediction CSV files            12
  Rows per optimized prediction CSV      9,486
  Convergence warnings                       0

The optimized prediction files were checked: each contains 3,162 unique
test sample indices, three operating points, and the same nine test
subjects. No missing values or duplicate records were found.

### Primary result: 95% target

  Metric                          Baseline    Optimized     Change
  --------------------------- ------------ ------------ ----------
  Known Acceptance Rate             96.50%   **96.68%**   +0.18 pp
  Known FRR                          3.50%        3.32%   -0.18 pp
  Unknown Recall                **16.00%**       15.61%   -0.39 pp
  Unknown FAR                   **84.00%**       84.39%   +0.39 pp
  Known Macro-F1                **0.7246**       0.6729    -0.0517
  Overall Open-Set Macro-F1     **0.6513**       0.6048    -0.0465
  Unknown AUROC                 **0.7040**       0.6834    -0.0205

The optimized model accepted slightly more known samples, but it
rejected fewer unknown samples and had worse Known Macro-F1, Overall
Open-Set Macro-F1, and AUROC.

### Comparison across all three operating points

    Target Metric                          Baseline   Optimized
  -------- --------------------------- ------------ -----------
       90% Known Acceptance                  94.09%      94.35%
       90% Unknown Recall                **20.92%**      19.50%
       90% Overall Open-Set Macro-F1     **0.6562**      0.6051
       95% Known Acceptance                  96.50%      96.68%
       95% Unknown Recall                **16.00%**      15.61%
       95% Overall Open-Set Macro-F1     **0.6513**      0.6048
       98% Known Acceptance              **98.60%**      98.56%
       98% Unknown Recall                **11.03%**      10.74%
       98% Overall Open-Set Macro-F1     **0.6422**      0.5996

At every operating point, the optimized model had lower Unknown Recall
and lower Overall Open-Set Macro-F1. Its AUROC was 0.6834, compared with
0.7040 for the baseline.

### Per-activity Unknown Recall comparison at the 95% target

  ------------------------------------------------------------------------
  Withheld activity    Test unknown     Baseline    Optimized       Change
                       samples            Recall       Recall
  -------------------- ------------ ------------ ------------ ------------
  Walking              496                 2.62%        1.61%     -1.01 pp

  Walking-Upstairs     471                 0.42%        0.42%      0.00 pp

  Walking-Downstairs   420                20.48%       15.24%     -5.24 pp

  Sitting              508                 5.12%        5.31%     +0.20 pp

  Standing             556                 6.12%        5.76%     -0.36 pp

  Laying               545                96.70%       96.51%     -0.18 pp

  Stand-To-Sit         23                  8.70%       13.04%     +4.35 pp

  Sit-To-Stand         10                 10.00%       10.00%      0.00 pp

  Sit-To-Lie           32                  6.25%        6.25%      0.00 pp

  Lie-To-Sit           25                  0.00%        0.00%      0.00 pp

  Stand-To-Lie         49                 24.49%       18.37%     -6.12 pp

  Lie-To-Stand         27                 11.11%       14.81%     +3.70 pp
  ------------------------------------------------------------------------

Across the 12 LOCO tasks:

-   Unknown Recall increased in 3 tasks.
-   Unknown Recall decreased in 5 tasks.
-   Unknown Recall was unchanged in 4 tasks.
-   Known Macro-F1 decreased in all 12 tasks.
-   Overall Open-Set Macro-F1 decreased in all 12 tasks.
-   Unknown AUROC decreased in 8 tasks and increased in 4.

### Interpretation

The selected gamma adjustment did not generalize into an overall
improvement on the official test evaluation.

The slight increase in Known Acceptance should not be interpreted as
better known-class recognition. Known Macro-F1 decreased in every LOCO
task, which indicates that the optimized model's accepted known samples
were less accurately classified among the 11 known labels.

The largest Unknown Recall declines occurred for:

-   `Stand-To-Lie`: -6.12 percentage points;
-   `Walking-Downstairs`: -5.24 percentage points.

The improvements for `Stand-To-Sit` and `Lie-To-Stand` did not offset
the declines elsewhere.

### Why did the internal gain not transfer?

The results are consistent with several possible explanations:

1.  **Pseudo-unknown and official test distributions differ.** The
    training-subject pseudo-unknown validation tasks may not fully
    represent the unknown activity patterns and user variation in the
    nine held-out subjects.
2.  **Candidate selection optimism.** The best result among several
    tested configurations can look better on the selection data than it
    will on new subjects.
3.  **Class-dependent response to gamma.** A single global gamma
    multiplier can affect different class-specific boundaries
    differently. The per-activity results show that some classes
    improved while others became harder to reject.
4.  **The Recall/AUROC trade-off was already visible in Step 6A.** The
    selected configuration improved internal Recall but had lower
    internal AUROC. The official test result confirms that the Recall
    gain was not robust.

These are plausible interpretations of the observed pattern, not proven
causal explanations. The available experiments do not isolate which
mechanism caused the test-set decline.

### Protocol-transparency note

The Step 6A code and saved selection metadata show that the official
test data were not used to fit models, calibrate thresholds, or
numerically select the winning candidate. However, the optimization
experiment itself was proposed after the baseline test results had
already been reviewed. Therefore, the Step 6B comparison should be
described accurately as a **frozen-candidate evaluation on the held-out
test subjects**, not as a fully preregistered, blind replication. No
further candidate was selected or tuned after Step 6B.

------------------------------------------------------------------------

## Step 7 --- Final Output Checklist and Result Freeze

### Initial purpose

Step 7 verifies that the baseline and, if performed, optimization
outputs have been saved in the intended locations and that the original
baseline remains intact.

### What was checked

The baseline archive contains:

``` text
results/one_class_svm/
├── loco_metrics.csv
├── per_class_metrics.csv
├── predictions/
│   ├── unknown_01.csv
│   └── ... unknown_12.csv
├── thresholds.json
├── normalization_stats.json
├── run_config.json
├── method_notes.md
├── warnings.json
├── summary.csv
├── per_unknown_class_primary.csv
├── basic_vs_transition.csv
├── basic_vs_transition_by_class.csv
├── primary_error_analysis.csv
└── false_acceptance_patterns.csv
```

The optimization archive contains:

``` text
results/one_class_svm_optimization/
├── optimization_pair_results.csv
├── optimization_candidate_summary.csv
├── optimization_by_pseudo_class.csv
├── selected_config.json
├── optimization_notes.md
└── nu005_g05__max/
    ├── optimized_loco_metrics.csv
    ├── optimized_per_class_metrics.csv
    ├── optimized_predictions/
    ├── optimized_thresholds.json
    ├── optimized_normalization_stats.json
    ├── optimized_warnings.json
    ├── optimized_summary.csv
    └── baseline_vs_optimized_primary_target.csv
```

### Result

The baseline and optimized result sets are both present in the supplied
archives. The baseline files remain separate from the optimized files.
Both runs completed all 12 LOCO tasks with empty warning lists.

### Final freeze decision

  -----------------------------------------------------------------------
  Item                    Frozen status           Decision
  ----------------------- ----------------------- -----------------------
  Baseline OCSVM          Complete                **Retain as final Route
                                                  C model**

  Step 5 baseline         Complete                Retain for the final
  analysis and figures                            report

  Step 6A optimization    Complete                Archive as a
  search                                          training-only
                                                  optimization experiment

  Selected configuration  Complete                Retain as an evaluated
  `nu005_g05__max`                                candidate, not the
                                                  final model

  Step 6B official-test   Complete                Report the result
  evaluation                                      without further tuning

  Feature-space redesign  Not performed           Do not mix into the
  (PCA / feature                                  frozen Route C result
  selection)
  -----------------------------------------------------------------------

The original baseline results must not be replaced by the optimized
outputs.

------------------------------------------------------------------------

## 4. Final Scientific Interpretation

### 4.1 What the baseline demonstrates

The baseline OCSVM can preserve a high rate of known-sample acceptance
at the 95% operating point (96.50%), but its unknown rejection is weak
overall (16.00% Unknown Recall). The detector is highly successful for
`Laying`, but this success does not generalize to most other withheld
activities.

This shows why a single overall score is insufficient. The per-activity
results expose severe differences between activity classes that would be
hidden by an aggregate metric.

### 4.2 What the threshold experiment demonstrates

The 90%, 95%, and 98% operating points show a consistent trade-off:

-   a stricter requirement for known acceptance reduces Known FRR;
-   the more permissive decision boundary accepts more unknown samples;
-   Unknown Recall and Overall Open-Set Macro-F1 decline as the target
    known acceptance increases.

The 95% point remains the correct primary point for team comparisons
because it is the shared project setting, not because it is the best
point for every metric.

### 4.3 What the Basic-versus-Transition analysis demonstrates

The Basic group mean is higher than the Transition group mean, but the
result is driven by `Laying`. Excluding `Laying`, the Basic mean is only
6.95%. The group medians are 5.62% for Basic and 9.35% for Transition.

The available results therefore do not justify a simple claim that Basic
activities are easier to reject. The six Transition classes also have
much smaller test supports, ranging from 10 to 49 samples, so their
individual Recall estimates are less stable.

### 4.4 What the optimization experiment demonstrates

The training-only search found a configuration that improved internal
macro pseudo-unknown Recall by 1.02 percentage points. That improvement
did not transfer to the official test evaluation. The optimized model
had lower Unknown Recall, AUROC, Known Macro-F1, and Overall Open-Set
Macro-F1 at the primary operating point.

The scientifically appropriate conclusion is not that optimization was
pointless. Rather, the experiment shows that a training-only validation
winner is not automatically a better model for unseen users, and that
Recall alone is not sufficient to select a robust open-set model.

### 4.5 Final Route C conclusion

The original OCSVM configuration is the better-supported Route C result
and should be retained as the final model:

``` text
nu = 0.05
kernel = "rbf"
gamma = "scale"
score aggregation = "max"
```

The optimized candidate should remain in the project archive as a
documented negative result. It should not replace the baseline in the
main Route C results table.

------------------------------------------------------------------------

## 5. Limitations and Claims That Must Be Kept Narrow

1.  **Limited activity universe.** The experiment evaluates only the 12
    HAPT activity classes, with one of those classes withheld per LOCO
    run. It does not demonstrate rejection of arbitrary real-world
    activities or unknown sensor distributions.
2.  **Limited participant population.** The official test set contains
    nine held-out subjects. Results should not be generalized to all
    users without additional evaluation.
3.  **Small transition-class test supports.** The transition classes
    have only 10--49 withheld test samples each. Their Recall values can
    change substantially with a small number of predictions.
4.  **High-dimensional feature space.** The model operates on 561
    features. High dimensionality and overlapping activity patterns may
    make class-specific OCSVM boundaries difficult to estimate.
5.  **Class-specific boundary assumptions.** Each OCSVM models one known
    class independently. The quality of its boundary depends on the
    distribution and number of training samples for that class.
6.  **Descriptive group comparison.** The Basic-versus-Transition means
    and medians are descriptive. The current analysis does not include
    an inferential statistical test establishing a significant group
    difference.
7.  **Validation-to-test generalization.** Step 6A's pseudo-unknown
    validation improvement did not transfer to Step 6B. Candidate
    selection uncertainty should be acknowledged.
8.  **Test-set exposure during experiment development.** The baseline
    test results were reviewed before the optimization study was added.
    Although the Step 6A selection procedure itself was training-only,
    the overall optimization direction was not conceived in a fully
    blind setting.
9.  **Course-method framing.** The team README advises describing
    One-Class SVM as an extension of the SVM family unless the course
    materials explicitly teach One-Class SVM. Do not claim the exact
    method was taught without checking the lecture materials.
10. **No deployment or medical claim.** These results do not establish a
    safe or reliable real-world monitoring system.

------------------------------------------------------------------------

## 6. Handoff to the Cross-Route Comparison Team

### 6.1 What Part C can provide

Part C can provide the following verified Route C materials to the
cross-route results lead:

-   OCSVM method description and decision rule;
-   12-LOCO baseline results;
-   primary 95% method metrics;
-   90% / 95% / 98% threshold sensitivity;
-   per-activity Unknown Recall and false-acceptance patterns;
-   Basic-versus-Transition descriptive analysis;
-   baseline figures and error-analysis outputs;
-   Step 6A optimization design and candidate results;
-   Step 6B baseline-versus-optimized comparison;
-   a clear final Route C model decision.

### 6.2 What remains necessary before answering RQ1

The overall project comparison must not be completed using Part C alone.
The team must still:

1.  Verify that Logistic Regression and NCC have all 12 LOCO runs.
2.  Verify that all routes use the same official subject split and the
    same class IDs.
3.  Verify that thresholds are selected using known OOF training-subject
    samples only.
4.  Confirm that each route reports the shared 95% primary operating
    point.
5.  Check for missing values, duplicate run keys, and inconsistent class
    names.
6.  Calculate mean and standard deviation across the 12 LOCO runs for
    each route.
7.  Compare Unknown Recall, Unknown FAR, Known FRR, Known Macro-F1,
    Overall Open-Set Macro-F1, AUROC, and runtime.
8.  Complete the required paired NCC B1/B2 comparison and matched
    Logistic Regression comparisons described in the team README.
9.  Inspect representative false acceptances and false rejections for
    all routes.
10. Write the final RQ1 conclusion only after the combined comparison
    table has been verified against the saved route outputs.

The README requires the final comparison to include the majority-class
baseline, closed-set Logistic Regression baseline, Logistic Regression
with rejection, NCC B1, NCC B2, and 11 × One-Class SVM. The Part C
result is only the last of these entries.

### 6.3 Recommended wording for the final team report

The following wording accurately summarizes the Route C evidence:

> The 11 × One-Class SVM approach achieved a 96.50% mean known-activity
> acceptance rate at the 95% calibration target, but its mean
> unknown-activity recall was 16.00%. Performance varied substantially
> across the withheld activities: Laying was rejected effectively, while
> Walking-Upstairs, Walking, and Lie-To-Sit were rarely rejected. The
> threshold-sensitivity experiment confirmed a trade-off between known
> acceptance and unknown rejection. A training-only pseudo-unknown
> search selected a lower gamma multiplier, but the resulting
> configuration did not improve the held-out test evaluation. At the
> primary operating point, the optimized model reduced Unknown Recall,
> AUROC, Known Macro-F1, and Overall Open-Set Macro-F1 relative to the
> baseline. We therefore retained the original OCSVM configuration as
> the final Route C model.

### 6.4 Recommended next research step

Do not continue tuning the same OCSVM configuration against the same
nine-subject test set. If the team later investigates PCA, feature
selection, or another feature-space redesign, perform the selection
inside the training-subject validation process. For a new confirmatory
claim, use a new independent subject holdout or an external dataset.
Otherwise, label additional results on the already-inspected test set as
exploratory.

------------------------------------------------------------------------

## 7. Reproducibility and Source-Artifact Map

### 7.1 Environment recorded in the baseline configuration

  Component      Recorded version
  -------------- ------------------
  Python         3.11.18
  NumPy          2.4.6
  pandas         3.1.2
  scikit-learn   1.9.1
  Random seed    42

### 7.2 Key baseline artifacts

  ---------------------------------------------------------------------------------
  Artifact                                                Purpose
  ------------------------------------------------------- -------------------------
  `results/one_class_svm/run_config.json`                 Baseline configuration
                                                          and environment

  `results/one_class_svm/loco_metrics.csv`                36
                                                          LOCO-by-operating-point
                                                          metric rows

  `results/one_class_svm/per_class_metrics.csv`           Per-class metrics

  `results/one_class_svm/predictions/`                    Per-LOCO test predictions
                                                          and scores

  `results/one_class_svm/thresholds.json`                 OOF-calibrated thresholds

  `results/one_class_svm/normalization_stats.json`        Class-specific OOF score
                                                          statistics

  `results/one_class_svm/summary.csv`                     Mean and standard
                                                          deviation across LOCO
                                                          runs

  `results/one_class_svm/basic_vs_transition.csv`         Basic-versus-Transition
                                                          summary

  `results/one_class_svm/primary_error_analysis.csv`      Primary-target error
                                                          records

  `results/one_class_svm/false_acceptance_patterns.csv`   Grouped unknown
                                                          false-acceptance patterns

  `results/one_class_svm/method_notes.md`                 Route C method and
                                                          leakage-prevention notes
  ---------------------------------------------------------------------------------

### 7.3 Key optimization artifacts

  ------------------------------------------------------------------------------------------------
  Artifact                                                                  Purpose
  ------------------------------------------------------------------------- ----------------------
  `results/one_class_svm_optimization/optimization_pair_results.csv`        Outer/pseudo-unknown
                                                                            pair results

  `results/one_class_svm_optimization/optimization_candidate_summary.csv`   Candidate ranking

  `results/one_class_svm_optimization/optimization_by_pseudo_class.csv`     Candidate performance
                                                                            by pseudo-unknown
                                                                            activity

  `results/one_class_svm_optimization/selected_config.json`                 Training-only selected
                                                                            configuration and
                                                                            selection metadata

  `results/one_class_svm_optimization/optimization_notes.md`                Selection rule and
                                                                            selected candidate

  `nu005_g05__max/optimized_loco_metrics.csv`                               Optimized 12-LOCO
                                                                            metrics

  `nu005_g05__max/optimized_per_class_metrics.csv`                          Optimized per-class
                                                                            metrics

  `nu005_g05__max/optimized_predictions/`                                   Optimized test
                                                                            predictions

  `nu005_g05__max/optimized_summary.csv`                                    Optimized mean and
                                                                            standard deviation

  `nu005_g05__max/baseline_vs_optimized_primary_target.csv`                 Paired 95% comparison
                                                                            by LOCO
  ------------------------------------------------------------------------------------------------

### 7.4 Figure files

The four baseline figures are:

``` text
figures/one_class_svm/
├── threshold_tradeoff.png
├── unknown_far_by_target.png
├── unknown_recall_by_class.png
└── basic_vs_transition_unknown_recall.png
```

Use the saved CSVs as the numerical source of truth. If a figure label
or displayed value differs from its CSV, regenerate the figure rather
than manually changing the result table.

------------------------------------------------------------------------

## 8. References

1.  Reyes-Ortiz, J., Anguita, D., Oneto, L., & Parra, X. (2015).
    *Smartphone-Based Recognition of Human Activities and Postural
    Transitions* \[Dataset\]. UCI Machine Learning Repository.
    https://doi.org/10.24432/C54G7M
2.  UCI Machine Learning Repository. *Smartphone-Based Recognition of
    Human Activities and Postural Transitions*.
    https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions
3.  Scikit-learn documentation: One-Class SVM, StandardScaler, grouped
    cross-validation, and evaluation metrics.
    https://scikit-learn.org/stable/
4.  Team project `README.md` --- *Open-Set Human Activity Recognition
    Across Unseen Users*, especially Sections 1--2, 4, 7--9, 11--12, and
    14--18.
5.  Part C notebook `PartC_OneClassSVM.html` --- execution record for
    Steps 1--7.
6.  Saved baseline and optimization CSV/JSON outputs listed in Section
    7.

------------------------------------------------------------------------

## Final Decision

**Freeze the original Baseline OCSVM as the final Technical Route C
model.** Keep the optimized `nu=0.05`, `gamma_multiplier=0.5`, `max`
configuration as a documented candidate that did not improve the
official test results. Preserve both result directories, use the
baseline values in the primary Route C results, and pass this analysis
to the cross-route integration lead. Do not claim an overall project
winner until Logistic Regression, NCC B1/B2, and OCSVM have been
compared under the common team protocol.
