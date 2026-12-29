# Borrower Default Risk Classification: Random Forest vs. SVM

Predicts whether a loan applicant will **default** or **repay in full**, comparing a tuned Random Forest and a tuned Support Vector Machine (RBF kernel) with scikit-learn.

> Individual project for **M505**, M.Sc. Data Science, AI and Digital Business, Gisma University of Applied Sciences (2026).

## Problem
Lenders lose money when they approve applicants who later default. Early identification of high-risk applications reduces losses while still approving creditworthy borrowers. Because missing a real defaulter is costlier than rejecting a good applicant, **recall on the default class** is the key metric.

## Dataset
- **Source:** [Kaggle – laotse/credit-risk-dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- 32,581 applicants, 11 features (age, income, employment length, loan amount, interest rate, loan grade, home ownership, prior defaults, …) and the target `default_flag`
- Class balance: about 78% non-default / 22% default
- The dataset is **not included** in this repository. Download it from Kaggle (free account required) and save it as `credit_risk_dataset.csv` in the same folder as the notebook.

## Approach
1. **Exploratory data analysis:** missing values, class imbalance, distributions, correlations
2. **Cleaning:** removed implausible rows (age > 100, employment > 60 years), median imputation
3. **Preprocessing:** one-hot encoding for categorical features, `StandardScaler` for numeric features
4. **Scaling experiment:** showed that unscaled features hurt the SVM but not the Random Forest
5. **Modelling:** Random Forest and SVM, both with `class_weight="balanced"`, stratified 80/20 split on an 8,000-row balanced sample
6. **Hyperparameter tuning:** 5-fold stratified `GridSearchCV`, optimising ROC-AUC
7. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices, feature importance (impurity and permutation), learning curve

## Results (test set)

| Metric | Random Forest | SVM (RBF) |
|---|---|---|
| Accuracy | **0.924** | 0.861 |
| F1 score | **0.789** | 0.702 |
| ROC-AUC | **0.918** | 0.901 |
| Recall (default) | 0.661 | **0.762** |

- **Random Forest** performed best overall.
- **SVM** caught more actual defaulters, at the cost of more false alarms.
- **Most important predictors:** income-to-loan ratio, annual income, interest rate and home ownership (renting).
- A lender focused on not missing defaults could use the SVM, or lower the Random Forest's decision threshold.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook credit_risk_classification.ipynb
```
Place `credit_risk_dataset.csv` next to the notebook first, then run all cells. A fixed `RANDOM_STATE = 42` makes the results reproducible.

## Tools
Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Jupyter

## Author
Rochelle Racelis
