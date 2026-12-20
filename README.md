# Open-Set Human Activity Recognition Across Unseen Users

**ECE4450J — Introduction to Machine Learning, Fall 2026 | Final Project | Team 13**

Jacob Raby · Gao Rongjun · Jian Yuhao

This project studies open-set human activity recognition (HAR) using wearable smartphone sensor features. The objective is to recognize learned activities from previously unseen users while identifying activities withheld from model development as **Unknown**.

The repository contains the original three technical routes, two reference baselines, an optimized One-Class SVM configuration, a collection of exploratory extension experiments, saved predictions and metrics, and the code used to generate the report figures.

## Contents

- [Research question and evaluation protocol](#research-question-and-evaluation-protocol)
- [Dataset](#dataset)
- [Methods and main results](#methods-and-main-results)
- [Environment setup](#environment-setup)
- [Repository structure](#repository-structure)
- [Reproducing the main experiments](#reproducing-the-main-experiments)
- [Extension experiments](#extension-experiments)
- [Results, figures, and metric definitions](#results-figures-and-metric-definitions)
- [Reproducibility and limitations](#reproducibility-and-limitations)

## Research question and evaluation protocol

Conventional activity classifiers assign every observation to a learned activity. Open-set recognition adds a rejection decision to identify observations that may belong to an unseen activity.

We investigate three questions.

1. Which method best balances recognition of known activities with rejection of an activity excluded from training?
2. How does the target known-activity acceptance rate change the known-versus-unknown recognition trade-off?
3. How do basic activities and rare postural transitions differ in recognition and rejection performance?

The main evaluation uses **12 Leave-One-Class-Out (LOCO) runs**. In each run, one of the 12 HAPT activities is withheld from fitting and calibration. The remaining 11 activities form the known label set. During evaluation, windows of the withheld activity receive the evaluation label `Unknown`.

The official HAPT subject-independent split is preserved. Development uses the 21 official training subjects, with three-fold subject-grouped validation. Evaluation uses the nine official test subjects. Every window belonging to a participant stays within the same grouped fold. Preprocessing, hyperparameter selection and rejection calibration are performed using the relevant training partitions of the reported procedure.

All three open-set routes produce a continuous novelty score, with larger values indicating stronger evidence of novelty. A rejection threshold is calibrated at the requested quantile of the known out-of-fold (OOF) novelty scores.

| Shared setting | Value |
| --- | --- |
| Random seed | 42 |
| Feature dimension | 561 |
| Known classes per LOCO run | 11 |
| Withheld classes per LOCO run | 1 |
| Number of LOCO runs | 12 |
| Development folds | 3, subject-grouped |
| Primary known-acceptance target | 95% |
| Additional operating points | 90%, 98% |

These values are recorded in [configs/project.yaml](configs/project.yaml).

## Dataset

We use the **Smartphone-Based Recognition of Human Activities and Postural Transitions (HAPT)** dataset, version 2.1, from the UCI Machine Learning Repository.

- Dataset: [UCI HAPT](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)
- DOI: [10.24432/C54G7M](https://doi.org/10.24432/C54G7M)
- Participants: 30 volunteers
- Sensors: waist-mounted smartphone accelerometer and gyroscope, sampled at 50 Hz
- Window length: 2.56 seconds, with 50% overlap
- Input: 561 time-domain and frequency-domain features per window

| Partition | Subjects | Windows |
| --- | ---: | ---: |
| Official training set | 21 | 7,767 |
| Official test set | 9 | 3,162 |
| Total | 30 | 10,929 |

| ID | Basic activity | ID | Postural transition |
| ---: | --- | ---: | --- |
| 1 | Walking | 7 | Stand-to-Sit |
| 2 | Walking Upstairs | 8 | Sit-to-Stand |
| 3 | Walking Downstairs | 9 | Sit-to-Lie |
| 4 | Sitting | 10 | Lie-to-Sit |
| 5 | Standing | 11 | Stand-to-Lie |
| 6 | Laying | 12 | Lie-to-Stand |

Postural transitions account for approximately 4.53% of the training windows and 5.25% of the test windows. This imbalance motivates class-balanced evaluation and activity-specific error analysis.

The original HAPT files are located in [data/raw/HAPT/](data/raw/HAPT/). The audited repository revision also includes the generated three-fold and four-fold partitions. The final experiments use the **three-fold** partitions.

If the HAPT files are absent in another checkout, obtain the official archive from the UCI page and extract it using this layout:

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
├── features.txt
├── features_info.txt
├── README.txt
└── RawData/
```

Please retain the official data documentation, cite the dataset, and observe the applicable terms of use. The original archive documentation includes a non-commercial-use restriction.

![Class distribution of the official HAPT partitions](figures/dataset_class_distribution.svg)

## Methods and main results

### Original technical routes

| Method | Approach | Implementation |
| --- | --- | --- |
| Majority Class | Always predict the most frequent known class in the training data. | [Part A](src/logistic_regression/part_a_final.py) |
| Closed-set LR | Multiclass logistic regression with all evaluation windows accepted. | [Part A](src/logistic_regression/part_a_final.py) |
| LR + Probability Threshold (Route A) | Use one minus the largest class probability as the novelty score. Calibrate the rejection threshold from known OOF predictions. | [Development](src/logistic_regression/part_a_dev.py), [evaluation](src/logistic_regression/part_a_final.py) |
| Improved Pooled KNN + Multinomial LR (Route B) | Compute one novelty score from pooled regularized-LDA nearest neighbors, optional PCA/LDA-residual evidence and a bounded transition-aware credit. Assign accepted samples using a separately tuned multinomial LR classifier. | [Route B notebook](src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb) |
| One-Class SVM (Route C) | Train 11 class-specific RBF One-Class SVMs. Normalize their OOF decision scores using class-specific medians and IQRs and use the strongest normalized score for the known prediction. | [Part C notebook](src/one_class_svm/PartC_OneClassSVM.ipynb) |
| Optimized One-Class SVM | Select the SVM configuration on training-subject pseudo-unknown tasks, then evaluate the frozen configuration. | [Part C notebook, Step 6](src/one_class_svm/PartC_OneClassSVM.ipynb) |

For Route A, the regularization strength is selected from `C = {0.01, 0.1, 1, 10}` using mean validation Macro-F1. Route B searches eight combinations of neighborhood size and distance aggregation on training-subject proxy activities, and 36 combinations of regularization strength, penalty and class weights for its second-stage LR. Route C starts with `nu = 0.05` and `gamma = scale`. Its published optimized configuration uses `nu = 0.05`, a gamma multiplier of 0.5, and maximum-score aggregation.

### Main results at the 95% target

The table reproduces the original archived route summaries with equal weight assigned to the 12 LOCO runs. The two closed-set baselines have no rejection operating point.

| Method | Known acceptance | Unknown recall | Known Macro-F1 | Open-set Macro-F1 | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority Class | 100.00% | 0.00% | 0.0272 | 0.0249 | – |
| Closed-set LR | 100.00% | 0.00% | 0.8271 | 0.7582 | 0.6289 |
| LR + Probability Threshold | 94.73% | 16.49% | **0.8215** | **0.7620** | 0.6289 |
| Improved Pooled KNN + LR | **97.37%** | **39.35%** | 0.7305 | 0.6867 | **0.8607** |
| One-Class SVM | 96.50% | 16.00% | 0.7246* | 0.6513 | 0.7040 |
| Optimized One-Class SVM | 96.68% | 15.61% | 0.6729* | 0.6048 | 0.6834 |

Bold entries mark the highest recorded value among the four open-set methods. 

\* The original One-Class SVM notebook computes Known Macro-F1 on true-known test rows. The later [metric-definition audit](extensions/open_set_recognition/results/00_baseline_verification/metric_definition_summary.csv) harmonizes this metric across the original routes by including unknown-to-known false positives. Under the harmonized definition, the original One-Class SVM obtains 0.6976 at the 95% target. Use the harmonized results for comparisons requiring the same F1 definition.

The main comparison shows complementary strengths. Improved Pooled KNN has the highest unknown recall and AUROC, while probability-threshold LR has the highest open-set Macro-F1 among the original open-set methods. The rare known transitions remain challenging, and subsequent extensions investigate how novelty calibration, complementary features, model fusion and sensor-specific models can improve these trade-offs.

Source files: [Route A summary](results/logistic_regression/summary.csv) · [Route B summary](results/pooled_knn_lr/threshold_sensitivity.csv) · [Route C summary](results/one_class_svm/summary.csv) · [optimized Route C summary](results/one_class_svm_optimization/nu005_g05__max/optimized_summary.csv).

![Sensitivity to the target known-acceptance rate](figures/threshold_sensitivity_comparison.svg)

## Environment setup

The project uses the Conda environment `ece4450j` with Python 3.10. The following specification targets Windows/Linux x86_64 and Apple Silicon macOS. CPU execution is supported. CUDA drivers are configured separately when GPU execution is available.

Clone the repository with its history, then enter the repository root.

```bash
git clone https://github.com/rongjungao040803/ECE4450J-T13-Final-Project.git
cd ECE4450J-T13-Final-Project
```

Save the following specification as `environment.yml` in the repository root if a copy has not already been provided.

```yaml
# ECE4450J, Fall 2026: run from the folder containing this file.
# conda env create -f environment.yml
# Supported baseline: Windows/Linux x86_64 and Apple Silicon macOS.
# CPU execution is supported; this file does not configure CUDA drivers.
name: ece4450j
channels:
  - conda-forge
  - nodefaults
dependencies:
  - python=3.10
  - pip
  - pip:
      - jupyterlab==4.3.5
      - ipykernel==6.29.5
      - nbconvert==7.16.6
      - numpy==1.26.4
      - pandas==2.2.3
      - matplotlib==3.9.4
      - seaborn==0.13.2
      - scikit-learn==1.6.1
      - pillow==11.1.0
      - torch==2.6.0
      - torchvision==0.21.0
      - transformers==4.49.0
      - datasets==3.3.2
```

Create and activate the environment, then register the Jupyter kernel.

```bash
conda env create -f environment.yml
conda activate ece4450j
python -m ipykernel install --user --name ece4450j --display-name "Python (ece4450j)"
```

Check the environment and start JupyterLab.

```bash
python --version
python -c "import numpy, pandas, sklearn, scipy, joblib, yaml, torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
jupyter lab
```

Select **Python (ece4450j)** for both project notebooks. The Part C notebook retains old kernel metadata from its development environment. Choose the registered kernel explicitly.

The root [requirements.txt](requirements.txt) records the original minimal dependencies. The extension experiments also preserve a [historical environment snapshot](extensions/open_set_recognition/configs/environment.txt) for audit purposes. Use the Conda specification above for the shared project environment.

Publication figure scripts require the genuine Times New Roman font, installed separately on the operating system. The LR-specific figure generators also accept a `--font-dir` argument and expect the regular, bold, italic and bold-italic TTF files with the names specified by those scripts.

## Repository structure

```text
ECE4450J-T13-Final-Project/
├── configs/
│   └── project.yaml
├── data/
│   ├── raw/HAPT/                      # Official HAPT data and documentation
│   └── preprocessed/
│       ├── 3-fold/                    # Final LOCO grouped validation splits
│       └── 4-fold/                    # Additional split configuration
├── src/
│   ├── common/                        # Shared utilities and comparison figures
│   ├── logistic_regression/           # Route A and LR-specific figures
│   ├── pooled_knn_lr/                 # Route B notebook and methodology figures
│   ├── one_class_svm/                 # Route C notebook and HTML export
│   ├── clustering/                    # Historical route namespace
│   └── analysis/                      # Reserved shared analysis namespace
├── results/
│   ├── logistic_regression/           # Baselines and Route A
│   ├── pooled_knn_lr/                  # Route B predictions, OOF scores and metrics
│   ├── one_class_svm/                  # Original Route C
│   ├── one_class_svm_optimization/     # Proxy-selected OCSVM results
│   └── PartC_Final_Experimental_Analysis.md
├── extensions/
│   └── open_set_recognition/
│       ├── configs/                    # Registered settings and environment records
│       ├── src/                        # E00–E21 experiment scripts
│       ├── results/                    # Extension outputs by experiment ID
│       ├── figures/                    # Extension comparison and robustness plots
│       └── logs/                       # Execution and audit logs
├── figures/                            # Main report figures
├── docs/                               # Additional experiment run guide
├── report/                             # Report submission directory
├── presentation/                       # Presentation submission directory
├── tests/                              # Reserved test directory
└── requirements.txt                    # Original dependency list
```

The `report/`, `presentation/`, `tests/`, `src/clustering/` and `src/analysis/` directories contain placeholder files in the audited revision. The experimental evidence is in the method-specific result directories and the extension archive.

## Reproducing the main experiments

Run the following commands from the repository root with `ece4450j` activated. Published results and figures are already saved. Use a separate working copy for experiments that write to existing result paths.

### 1. Prepare and validate the grouped splits

The supplied three-fold split files are sufficient for the main experiments. To regenerate the partitions from the official training set, run:

```bash
python -m src.common.splits
```

This produces both `data/preprocessed/3-fold/` and `data/preprocessed/4-fold/`. Each LOCO directory contains `fold_*/Train/` and `fold_*/Validation/` text files, including the original feature rows, labels, subject IDs and zero-based source-row indices.

Dataset exploration can be reproduced using:

```bash
python -m src.common.plot_class_distribution
```

### 2. Route A — Logistic Regression

The development script selects `C` and three rejection thresholds for a specified withheld activity. The final script consumes the saved development configurations to evaluate the majority baseline, closed-set LR and thresholded LR.

The archived Part A scripts retain their original directory-relative path constants. The following root-relative invocations resolve the paths for the current repository layout without changing the model settings.

```bash
python -c "from pathlib import Path; import src.logistic_regression.part_a_dev as d; d.WORK_DIR=Path.cwd(); d.FOLD_ROOT=d.WORK_DIR/'data/preprocessed/3-fold'; [d.tune_and_calibrate(i) for i in range(1,13)]"
python -c "from pathlib import Path; import src.logistic_regression.part_a_final as f; f.ROOT=Path.cwd(); f.DATA=f.ROOT/'data/raw/HAPT'; f.DEV=f.ROOT/'results/dev'; f.DEST=f.ROOT/'results/logistic_regression_reproduced'; f.main()"
```

The first command saves the 12 development configurations in `results/dev/`. The second writes results to a new `results/logistic_regression_reproduced/` directory, preserving the archived `results/logistic_regression/` output. The final script requires an unused output directory.

### 3. Route B — Improved Pooled KNN + Logistic Regression

Open [src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb](src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb) using the `ece4450j` kernel and execute its cells in order.

The notebook performs data and grouped-fold auditing, proxy-unknown neighbor search, OOF threshold calibration, multinomial LR hyperparameter selection, final refitting, test evaluation and figure generation. Gate settings and LR candidate configurations are defined in the notebook, while the shared settings are read from `configs/project.yaml`.

Expected outputs are in `results/pooled_knn_lr/`, including the gate and LR selection tables, OOF scores, prediction files, thresholds, per-class metrics, timing records and locally generated trained models. The notebook uses CUDA if available and otherwise uses the CPU.

![Route B architecture](figures/route_b_architecture.svg)

### 4. Route C — One-Class SVM

Open [src/one_class_svm/PartC_OneClassSVM.ipynb](src/one_class_svm/PartC_OneClassSVM.ipynb) in the same kernel. Follow the notebook cells in order:

1. Configure the repository paths and audit the three-fold LOCO splits.
2. Run the LOCO1 smoke test and inspect the output.
3. Run the full 12-LOCO experiment with `RUN_FULL_EXPERIMENTS = True`.
4. Aggregate the results and create the Route C figures.
5. Run Step 6A with `RUN_TRAIN_ONLY_OPTIMIZATION = True` to select the optimized configuration.
6. Run Step 6B with `RUN_OPTIMIZED_FINAL_EVALUATION = True` to evaluate the frozen selection.

The notebook provides resume flags for the original and optimized final runs. The original results are saved under `results/one_class_svm/` and the optimized results under `results/one_class_svm_optimization/`.

An additional guide is available in [docs/PartC_Run_Guide.md](docs/PartC_Run_Guide.md). Use the shared `ece4450j` environment and the notebook already included in this repository.

### 5. Regenerate the common figures

The final figure scripts read the available local result files. The threshold and confusion-matrix scripts also contain archived, verified values for missing result sets so the published figures can be reproduced from a partial checkout.

```bash
python src/common/plot_class_distribution.py
python src/common/plot_confusion_matrices.py
python src/common/plot_threshold_sensitivity.py
python src/pooled_knn_lr/plot_route_b_architecture.py
python src/pooled_knn_lr/plot_route_b_components.py
```

The LR-specific methodology and extension-comparison figures can be generated with the following commands on a system containing the expected Times New Roman font files.

```bash
python src/logistic_regression/generate_lr_methodology.py --out figures
python src/logistic_regression/generate_report_figures.py --out figures
```

Use `--font-dir` for the directory containing the four Times New Roman faces on other platforms. The scripts validate the font files and embed the fonts into the PDF outputs.

## Extension experiments

The original routes are followed by additional controlled and exploratory experiments in [extensions/open_set_recognition/](extensions/open_set_recognition/). These examine detector complementarity, calibration, alternative score functions, feature corruption, multiple unknown classes, nonlinear classifiers, sensor-specific models, compact prototypes and score fusion.

The following table maps the major experiment groups to their source scripts and saved output directories. Paths are relative to `extensions/open_set_recognition/`.

| ID | Purpose | Source under `src/` | Results under `results/` |
| --- | --- | --- | --- |
| E00 | Recompute and harmonize the original evaluation metrics | `e00_metric_audit.py` | `00_baseline_verification` |
| E01 | Analyze detector complementarity and error overlap | `e01_detector_complementarity.py`, `e01_figures.py` | `01_detector_complementarity` |
| E02–03 | Alternative novelty scores and class-conditional calibration | `e02_e03_novelty_calibration.py` | `02_alternative_novelty_scores`, `03_class_conditional_calibration` |
| E04 | Hybrid classifiers and score fusion | `e04_hybrid_classifiers.py`, `e04_reconstruct_ocsvm.py`, `e04_score_fusion.py` | `04_hybrid_recognition` |
| E05 | Multiple withheld activities | `e05_multiple_unknown.py` | `05_multiple_unknown_activities` |
| E06–07 | Feature-level corruption, sensor loss, and early extension audit | `e06_feature_robustness.py`, `e07_final_audit.py` | `06_sensor_robustness`, `07_final_synthesis` |
| E08–09 | KNN calibration and robust feature geometry | `e08_knn_calibration.py`, `e09_robust_geometry.py` | `08_knn_calibration`, `09_robust_geometry` |
| E10–11 | Training-selected score fusion and final robustness evaluation | `e10_optimized_fusion.py`, `e11_final_robustness.py` | `10_optimized_fusion`, `11_final_robustness` |
| E12 | Cascaded recognition, robustness and runtime by cascade family | `e12_cascaded_recognition.py`, `e12_family_timing.py` | `12_cascaded_recognition` |
| E13–14 | Nonlinear MLP, random forest and SVM representations and hybrid gates | `e13_nonlinear.py`, `e14_nonlinear_hybrids.py` | `13_nonlinear_representation`, `14_nonlinear_hybrids` |
| E15–16 | Sensor-specific experts and corruption-aware training/calibration | `e15_sensor_experts.py`, `e16_corruption_aware.py` | `15_sensor_experts`, `16_corruption_aware` |
| E17 | Compact prototypes versus exact nearest-neighbor search | `e17_compact_prototypes.py` | `17_compact_prototypes` |
| E18–19 | Learned novelty fusion and matched calibration ensembles | `e18_learned_fusion.py`, `e19_matched_calibration.py` | `18_learned_fusion`, `19_matched_calibration` |
| E20 | Temporal analysis preflight | Skipped | The local HAPT window order and recording boundaries were insufficiently verified. |
| E21 | Frozen final comparison and subject-level uncertainty analysis | `e21_final_comparison.py` | `21_final_comparison` |

### Navigating the extension archive

Start with the final E21 outputs:

- [Core comparison](extensions/open_set_recognition/results/21_final_comparison/core_summary.csv)
- [Per-activity metrics](extensions/open_set_recognition/results/21_final_comparison/per_activity_metrics.csv)
- [Subject-bootstrap intervals](extensions/open_set_recognition/results/21_final_comparison/subject_bootstrap_intervals.csv)
- [Paired subject-bootstrap comparisons](extensions/open_set_recognition/results/21_final_comparison/paired_subject_bootstrap.csv)
- [Leave-one-subject-out sensitivity](extensions/open_set_recognition/results/21_final_comparison/leave_one_subject_out_sensitivity.csv)
- [Historical experiment catalog](extensions/open_set_recognition/results/21_final_comparison/historical_catalog.csv)
- [Completeness audit](extensions/open_set_recognition/results/21_final_comparison/completeness_audit.csv)

E21 records 141 operating points and 1,692 LOCO-level records in its core comparison, plus a catalog of 2,517 historical result rows. It evaluates frozen configurations under full-feature, accelerometer-only expert and gyroscope-only expert conditions. The registered uncertainty analysis uses 2,000 paired whole-subject bootstrap resamples of the nine official test subjects.

For example, at the 95% target in the full-feature condition, the E12 KNN-to-entropy cascade family achieves 97.16% known acceptance, 30.71% unknown recall and 0.7806 open-set Macro-F1. This illustrates the extension's focus on improving the balance between recognition and rejection using complementary evidence. These are exploratory comparisons on the same official test split.

![Historical extension trade-offs](extensions/open_set_recognition/results/21_final_comparison/figures/historical_tradeoffs.svg)

### Rebuilding extension experiments

The saved CSVs, figures and audit records can be examined directly. Full extension reruns are more involved because later experiments depend on earlier model checkpoints, frozen selections and score caches. The extension `.gitignore` excludes generated `model_cache/` directories, while the root `.gitignore` excludes the generated Route B model directory. Regenerate these artifacts or restore the corresponding saved checkpoints before rebuilding downstream experiments.

Some early extension scripts use legacy development paths. In a separate reproduction checkout, adapt the path constants to the current layout as needed:

- E01: use `ROOT / "data/raw/HAPT/Test"` as the raw test directory.
- E02–03: set `LOCAL = ROOT` so both the HAPT files and the Route A `results/dev/` configurations resolve.
- E04's OCSVM reconstruction, E05, E06 and E09: set `RAW = ROOT / "data/raw/HAPT"`.
- E06: set `FEATURES = ROOT / "data/raw/HAPT/features.txt"` when using the bundled feature metadata.

Use the same data and frozen settings when updating these path constants. The early experiments create the model cache, OCSVM score cache, PCA/geometry score cache and feature map needed by the later experiments.

Run the scripts from the repository root. The early experiment sequence is:

```bash
python extensions/open_set_recognition/src/e00_metric_audit.py
python extensions/open_set_recognition/src/e01_detector_complementarity.py
python extensions/open_set_recognition/src/e01_figures.py
python extensions/open_set_recognition/src/e02_e03_novelty_calibration.py
python extensions/open_set_recognition/src/e04_reconstruct_ocsvm.py
python extensions/open_set_recognition/src/e04_hybrid_classifiers.py
python extensions/open_set_recognition/src/e04_score_fusion.py
python extensions/open_set_recognition/src/e05_multiple_unknown.py
python extensions/open_set_recognition/src/e06_feature_robustness.py
python extensions/open_set_recognition/src/e07_final_audit.py
python extensions/open_set_recognition/src/e08_knn_calibration.py
python extensions/open_set_recognition/src/e09_robust_geometry.py
```

From E10 onward, development and test evaluation are explicit phases for the experiments that perform new selection or fitting.

| Script | Phases or invocation |
| --- | --- |
| `e10_optimized_fusion.py` | `--phase develop`, then `--phase test` |
| `e11_final_robustness.py` | `--phase harmonize`, then `--phase robustness` |
| `e12_cascaded_recognition.py` | `--phase self-test`, `develop`, `test`, `robustness` |
| `e12_family_timing.py` | Run after E12's frozen selection is available |
| `e13_nonlinear.py` | `--phase develop`, then `--phase test` |
| `e14_nonlinear_hybrids.py` | Run after E13 |
| `e15_sensor_experts.py` | `--phase self-test`, `develop`, `test` |
| `e16_corruption_aware.py` | `--phase self-test`, `develop`, `test` |
| `e17_compact_prototypes.py` | `--phase self-test`, `develop`, `test` |
| `e18_learned_fusion.py` | `--phase develop`, then `--phase test` |
| `e19_matched_calibration.py` | `--phase develop`, then `--phase test` |
| `e21_final_comparison.py` | `--phase self-test`, `reconstruct`, `summarize` |

For instance, the E21 entry points are:

```bash
python extensions/open_set_recognition/src/e21_final_comparison.py --phase self-test
python extensions/open_set_recognition/src/e21_final_comparison.py --phase reconstruct
python extensions/open_set_recognition/src/e21_final_comparison.py --phase summarize
```

E21 reconstruction requires the corresponding E12, E13, E15, E17, E18 and E19 artifacts. Some extensions also use Git history (including baseline commit `e6063df`) and validate hashes of frozen data, code and model artifacts. The published E21 evaluation is already complete. Several scripts deliberately refuse to replace completed results or frozen registrations. Use an independent reproduction checkout with the required dependency artifacts and unused output destinations. Options such as `--out` and `--only` are supported by the scripts that declare them. A full rebuild of ignored historical checkpoints is an additional computation.

## Results, figures, and metric definitions

The main saved outputs contain:

- `loco_metrics.csv` — one row per LOCO run and operating point.
- `summary.csv` or `threshold_sensitivity.csv` — means and variation across LOCO runs.
- `per_class_metrics.csv` — precision, recall, F1 and support for each evaluated class.
- `predictions/unknown_*.csv` — per-window test labels, predictions, novelty scores and rejection decisions.
- `thresholds.json`, `run_config.json`, OOF data and selection tables — the recorded model settings and calibration evidence.

The principal measures are Known Acceptance Rate, Unknown Recall, Known Macro-F1, Overall Open-Set Macro-F1, AUROC, per-class recall, and training and prediction runtime. Unknown Recall is macro-averaged across the 12 individual withheld activities in the main comparisons. The common all-sample Known Macro-F1 convention includes false acceptance of unknown windows as false positives for the corresponding known class. The open-set Macro-F1 includes the Unknown output as an additional evaluation label.

The confusion matrices pool window/run counts over the 12 LOCO evaluations and normalize each true-label row. Their Unknown row reflects activity frequency, so the diagonal is a pooled recall, compared with the class-equally-weighted mean reported in the main summary table.

![Confusion matrices at 95% target](figures/confusion_matrices_95.svg)

Additional outputs include the [Route B gate component figure](figures/route_b_gate_components.pdf), [LR methodology figure](figures/lr_methodology.pdf), [Route C analysis report](results/PartC_Final_Experimental_Analysis.md), and [extension results comparison](figures/extension_results_comparison.pdf).

Runtime values are recorded as per-LOCO fitting and prediction times. Route B's reported training time includes proxy gate search, threshold calibration and LR selection/refitting. The optimized One-Class SVM's separate training-only optimization search is recorded separately from its final per-run timing. The measured runtimes depend on the execution platform and available hardware.

## Reproducibility and limitations

- The official 21-subject Train and nine-subject Test partition is preserved. All reported final fitting and threshold calibration procedures use the relevant development data.
- The single-unknown protocol with subject grouping is central to the project. The 90%, 95% and 98% values are calibration targets. The actual test acceptance rates are reported separately.
- Earlier development of Route B and the extension experiments included inspection of results on the official test split. Their subsequent frozen comparisons on that split are exploratory evidence. E21 records this constraint and uses paired whole-subject bootstrap intervals as descriptive uncertainty estimates.
- HAPT contains only 30 participants under controlled recording conditions. Rare transitions have limited test support, and overlapping windows from the same subject are statistically dependent.
- The sensor-loss and corruption experiments simulate perturbations at the engineered-feature level. Sensor-specific experts assume known sensor availability.
- Computational timings are collected in the development environment. Smartphone-level energy consumption, memory requirements and real-world latency require separate measurements.

## References

Reyes-Ortiz, J. L., Anguita, D., Oneto, L., and Parra, X. (2015).
*Smartphone-Based Recognition of Human Activities and Postural Transitions*.
UCI Machine Learning Repository. [https://doi.org/10.24432/C54G7M](https://doi.org/10.24432/C54G7M).

The repository also uses [scikit-learn](https://scikit-learn.org/), [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/) and [Matplotlib](https://matplotlib.org/) for modeling, analysis and visualization.

