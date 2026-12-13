# Step 6A — Training-only optimization result

Primary target: 95%
Official test set used for selection: No

## Selected configuration

- Model setting: `nu005_g05`
- nu: `0.05`
- gamma multiplier: `0.5`
- score aggregation: `max`

- Macro pseudo-unknown Recall: 0.1832
- Macro pseudo-unknown AUROC: 0.6586
- Mean known acceptance: 0.9499

This configuration was selected only from training-subject pseudo-unknown validation. It must be frozen before Step 6B evaluates the official test set.