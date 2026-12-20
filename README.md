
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
