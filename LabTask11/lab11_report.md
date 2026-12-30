# Lab 11 report: predicting medical charges

**Dataset:** mirichoi0218/insurance (same as Labs 9 and 10), processed file insurance_processed.csv
Source: https://www.kaggle.com/datasets/mirichoi0218/insurance
**Target (y):** charges. **Inputs (X):** all other 9 columns.
**Split:** 80/20 with random_state=42: 1069 training rows, 268 test rows.
**Model:** scikit-learn LinearRegression (regression, because charges is numeric).

## Test-set results
| Metric | Value | Meaning |
|---|---|---|
| MAE | 4177.05 | Predictions are off by about 4177 on average |
| RMSE | 5956.34 | Penalises large errors more; higher than MAE, so some errors are large |
| R-squared | 0.8069 | The model explains about 81% of the variation in test charges |

These are test results, not training accuracy.

## Interpretation
The model fits reasonably well, but an average error of about 4177 is large for low-cost cases.
Smoker has the largest coefficient: with other inputs fixed, the model predicts about 23078
more for a smoker. This is an association, not proof of cause. Coefficient sizes are not
directly comparable across inputs with different units.

## Saved model
insurance_model.joblib was reloaded and gave the same test predictions.
Only load joblib files that you trust, and use the same scikit-learn version (1.9.1 here).

## Limitation and improvement
Linear regression assumes straight-line effects and cannot learn combined effects, such as
BMI mattering more for smokers, unless such a term is added. Try a smoker x BMI feature or a
random forest, and compare using cross-validation on the training data.

Drafted with help from Claude (Anthropic). Library: scikit-learn (Pedregosa et al., 2011).
