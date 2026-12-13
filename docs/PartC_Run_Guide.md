# Part C — One-Class SVM Run Guide

## 1. Place the notebook

Extract `PartC_Code_Package.zip` into the project root:

`ECE4450J-T13-Final-Project/`

The notebook will be placed at:

`src/one_class_svm/PartC_OneClassSVM.ipynb`

## 2. Register the Conda kernel (once)

In CMD or Anaconda Prompt:

```cmd
conda activate ece4450jfinal
cd /d "E:\Academic\01_SJTU\2026_fall\ECE4450J\Final_Project\ECE4450J-T13-Final-Project"
python -m ipykernel install --user --name ece4450jfinal --display-name "Python (ece4450jfinal)"
```

Open the notebook in VS Code or Jupyter and select `Python (ece4450jfinal)`.

## 3. Run in order

1. Run the project-path/configuration cell.
2. Run the raw HAPT data validation cell.
3. Run the existing 3-fold LOCO split audit.
4. Run the LOCO1 smoke test.
5. Inspect its metrics and output files.
6. Change `RUN_FULL_EXPERIMENTS = False` to `True` in the full-run cell.
7. Run the full 12-LOCO experiment.
8. Run the result aggregation and figure-generation cell.

## 4. Important

- Do not run `python -m src.common.splits` again. The notebook uses the existing `data/preprocessed/3-fold/` split files.
- The 4-fold files are ignored because `configs/project.yaml` specifies `n_group_folds: 3`.
- The notebook does not edit Logistic Regression or NCC outputs.
- The smoke test is saved separately under `results/one_class_svm_smoke_test/`.
- Final Route C outputs go to `results/one_class_svm/`.
- Figures go to `figures/one_class_svm/`.
- The full run can be resumed: completed LOCO runs are skipped if all three acceptance targets and their prediction file are already saved.
- Primary `nu=0.05` is implemented. The optional `nu={0.01, 0.10}` sensitivity check is not part of the required primary run and can be added only if time permits.

## 5. Expected final Route C files

See the final checklist in the notebook. The main files for integration are:

- `results/one_class_svm/loco_metrics.csv`
- `results/one_class_svm/per_class_metrics.csv`
- `results/one_class_svm/predictions/unknown_01.csv` through `unknown_12.csv`
- `results/one_class_svm/thresholds.json`
- `results/one_class_svm/normalization_stats.json`
- `results/one_class_svm/run_config.json`
- `results/one_class_svm/method_notes.md`
