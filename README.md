# CENG 463 Machine Learning - Take-Home Midterm

End-to-end supervised-learning study: data preparation and leakage control (Q1), classification and
error analysis (Q2), regression and regularization (Q3), trees and ensembles (Q4), and robustness,
statistical comparison and model selection (Q5).

- Classification data (Q1, Q2, Q4, Q5): Telco Customer Churn (OpenML, `Telco-Customer-Churn`, v1), N = 7,043
- Regression data (Q3): California Housing (scikit-learn), deterministic sample of N = 6,000
- Report: `report/main.tex` (source) and `report/main.pdf` (compiled)
- Public repository: https://github.com/FurkanQ7/CENG463-Midterm

## Repository structure

```
data/        download_data.py (optional local CSV copies of the raw data)
notebooks/   Q1_Q2_Q4_Q5_classification.ipynb, Q3_regression.ipynb
outputs/
  figures/   all saved figures (.png)
  tables/    all saved tables (.csv)
report/      main.tex, main.pdf
requirements.txt
README.md
```

## How to reproduce

1. Create an environment with Python 3.13 (other recent 3.x versions should work) and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. The notebooks download the datasets themselves (`fetch_openml`, `fetch_california_housing`), so an
   internet connection is needed on the first run. Optionally store local CSV copies:
   ```bash
   python data/download_data.py
   ```
3. Run the notebooks from the `notebooks/` directory (they write to `../outputs/`):
   ```bash
   cd notebooks
   jupyter nbconvert --to notebook --execute --inplace Q1_Q2_Q4_Q5_classification.ipynb
   jupyter nbconvert --to notebook --execute --inplace Q3_regression.ipynb
   ```
   Or open them in Jupyter and use *Restart & Run All*. The Q4 grid searches are the slowest part.
4. Compile the report (figures are read from `../outputs/figures/`):
   ```bash
   cd report
   pdflatex main.tex
   pdflatex main.tex
   ```

## Experimental protocol (summary)

- Random seed: `RANDOM_SEED = 42` for all splits, cross-validation, models, bootstrap and noise generation.
- Partitions: stratified 70 / 15 / 15 train / validation / test (classification: 4,930 / 1,056 / 1,057;
  regression: 4,200 / 900 / 900). All imputation, scaling, encoding and feature selection are fitted on
  training data only (inside pipelines / CV folds).
- Hyperparameters are tuned with 5-fold CV on the training set; candidates are compared on the validation set.
- The test set is used only once, at the end (Q5-e for classification, final evaluation in Q3).
- Wall-clock timings (Q4 table, speed criterion of the Q5 decision matrix) depend on the machine and vary
  slightly between runs; all other results are deterministic for the given seed and library versions.

## Which notebook produces what

| Question | Notebook | Main outputs |
|---|---|---|
| Q1 | `Q1_Q2_Q4_Q5_classification.ipynb` | `q1_dataset_audit.csv`, `q1_split_comparison.csv`, `q1_leakage_demo.csv` |
| Q2 | `Q1_Q2_Q4_Q5_classification.ipynb` | `q2_validation_results.csv`, `q2_imbalance_comparison.csv`, `q2_error_patterns.csv`, `q2_error_pattern_counts.csv`, `q2_misclassified_examples.csv`, `q2_confusion_matrices.png`, `q2_roc_pr_curves.png` |
| Q3 | `Q3_regression.ipynb` | `q3_validation_results.csv`, `q3_coefficients.csv`, `q3_top5_residuals.csv`, `q3_*.png` |
| Q4 | `Q1_Q2_Q4_Q5_classification.ipynb` | `q4_model_comparison.csv`, `q4_gini_vs_entropy.csv`, `q4_rf_study.csv`, `q4_boosting_curves.csv`, `q4_importance_comparison.csv`, `q4_permutation_importance.csv`, `q4_*.png` |
| Q5 | `Q1_Q2_Q4_Q5_classification.ipynb` | `q5_cv_stability.csv`, `q5_robustness.csv`, `q5_mcda_*.csv`, `q5_final_test_results.csv`, `q5_robustness.png` |

## Hardware and software environment

- Machine: Windows (x64) laptop, 16 GB RAM, NVIDIA RTX 4060 Laptop GPU (not used; all models are CPU scikit-learn models)
- CPU: 12th Gen Intel Core i7-12650H
- Python 3.13
- numpy 2.3.3, pandas 3.1.2, scipy 1.16.2, scikit-learn 1.9.1, matplotlib 3.10.6, seaborn 0.13.2
- LaTeX: pdfLaTeX (Overleaf)
