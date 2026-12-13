# Part C — OCSVM Results Summary

Primary target: 95%

## Threshold sensitivity

| Target | Known Acceptance | Known FRR | Unknown Recall | Unknown FAR | Known Macro-F1 | Overall Open-Set Macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 90% | 0.9409 | 0.0591 | 0.2092 | 0.7908 | 0.7258 | 0.6562 |
| 95% | 0.9650 | 0.0350 | 0.1600 | 0.8400 | 0.7246 | 0.6513 |
| 98% | 0.9860 | 0.0140 | 0.1103 | 0.8897 | 0.7196 | 0.6422 |

## Basic vs Transition

| Group | Number of withheld classes | Mean Unknown Recall | Median Unknown Recall |
|---|---:|---:|---:|
| Basic | 6 | 0.2191 | 0.0562 |
| Transition | 6 | 0.1009 | 0.0935 |

Basic mean excluding Laying: 0.0695.
The Basic-group mean is strongly influenced by Laying. Do not conclude that Basic activities are generally easier to reject from the two-group mean alone.

## Interpretation reminder

Unknown FAR is bounded between 0 and 1. Figure 2 therefore displays the per-LOCO distribution rather than symmetric mean ± standard-deviation bars, which can extend beyond the metric bounds.
Figure 4 displays the six class-level values in each group; the group mean and median are descriptive summaries, not confidence intervals.
The evaluation covers the 12 HAPT activities and the stated unseen-subject test set only.

Primary error cases saved to `E:/Academic/01_SJTU/2026_fall/ECE4450J/Final_Project/ECE4450J-T13-Final-Project/results/one_class_svm/primary_error_analysis.csv`.