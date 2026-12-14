# Route B gate refinement with multinomial Logistic Regression

Run src/pooled_knn_lr/route_b_pooled_knn_lr_best.ipynb in the ece4450j kernel.

Stage 1 evaluates a pooled LDA kNN distance and a partly whitened PCA neighborhood. The Notebook selects k and distance aggregation on subject-grouped Train proxy folds. Route B-specific gate and Logistic Regression settings are defined directly in the Notebook, while configs/project.yaml provides only the shared experimental protocol. The shared known-only folds calibrate a single gate at the 90%, 95% and 98% targets.

Stage 2 uses multinomial Logistic Regression in all twelve LOCO runs. Each model has eleven known classes. The original 36-candidate grid is ranked by known-only grouped OOF Macro-F1. Every gate and cutoff in the same LOCO uses the identical frozen LR checkpoint.

Both stages and all thresholds were frozen using official Train only. Earlier iterations examined the official Test set, so the results on that split are exploratory.

## Metrics and aggregation

The main performance and runtime means and sample standard deviations weight the 12 LOCO runs equally. Known Macro-F1 averages the 11 known labels in each LOCO. Known windows rejected as Unknown count as missed instances, and unknown windows assigned a known label count against that label's precision. Open-set Macro-F1 includes Unknown as the twelfth label. AUROC uses the continuous novelty score with Unknown as positive. Known per-activity recall averages the 11 LOCO runs in which that activity is known. The withheld-activity table reports each class's Unknown Recall in its own LOCO run.

The primary confusion matrix pools window/run counts across the 12 evaluations. Its cell text gives counts and its color gives the percentage within the true-label row. Each test window can contribute in multiple LOCO runs. Training time includes gate selection, detector calibration and refitting, and classifier selection and fitting. Prediction time includes detector scoring and the threshold and LR decision at each target.

## Observed results

- The 95% target achieved Known Acceptance Rate 97.37%, Unknown Recall 39.35%, Known Macro-F1 0.7305, Open-set Macro-F1 0.6867 and AUROC 0.8607.
- Basic-activity Unknown Recall was 17.57%, and postural-transition Unknown Recall was 61.12%. The lowest LOCO Unknown Recall was 0.00% for Walking.
- The 95% target is the shared primary operating point. The 90% and 98% targets show how accepting more known windows changes Unknown Recall.

## Representative errors and limitations

Overlapping activity neighborhoods can make an unseen activity resemble known windows. Rare activities can have sparse support in the reference index. A larger k looks for broader support and can penalize small regions of valid known data.

- unknown_accepted in LOCO 4, zero-based test row 24, subject 2. True activity Sitting, predicted Standing, score -0.387 and threshold 2.337. Each example has the largest absolute threshold margin for its error type at the primary target.
- known_rejected in LOCO 2, zero-based test row 530, subject 4. True activity Sit-To-Stand, predicted Unknown, score 3.546 and threshold 2.049. Each example has the largest absolute threshold margin for its error type at the primary target.
- accepted_known_misclassified in LOCO 10, zero-based test row 1185, subject 10. True activity Sitting, predicted Standing, score -0.381 and threshold 1.828. Each example has the largest absolute threshold margin for its error type at the primary target.
