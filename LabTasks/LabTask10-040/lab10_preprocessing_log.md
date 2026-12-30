# Lab 10 preprocessing log

## Dataset (same as Lab 9)
- Identifier: mirichoi0218/insurance (Medical Cost Personal Datasets)
- Source: https://www.kaggle.com/datasets/mirichoi0218/insurance
- Copy used: https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv
- Target: charges. Features: age, sex, bmi, children, smoker, region
- Raw file: insurance.csv (unchanged). Processed file: insurance_processed.csv

## EDA summary
- 1338 rows, 7 columns (2 integer, 2 decimal, 3 text)
- No missing values; 1 exact duplicate row
- age 18 to 64 (mean 39.21); bmi mean 30.66; charges 1121.87 to 63770.43
- charges is right-skewed: mean 13270.42 is above median 9382.03
- Median charges: smokers 34456.35, non-smokers 7345.41 (an association, not proof of cause)

## Changes
| Step | Change | Why |
|---|---|---|
| 1 | Removed 1 duplicate row (1338 to 1337 rows) | A repeated record would be counted twice. There is no ID column, so it could be two similar people; removed as the task requires. |
| 2 | Missing values: median for numbers, mode for text. No values changed. | None were missing. The median is less affected by extreme values. |
| 3 | sex, smoker, region: text to category | They are fixed groups. Other types were already correct. |
| 4 | sex: female=0, male=1; smoker: no=0, yes=1 | Two-value columns need only 0 and 1. |
| 5 | region: one-hot encoded into 4 columns | Regions have no order, so numbering them 0 to 3 would be misleading. |

Outliers were kept, because high medical charges can be real values. Nothing was scaled and no model was trained.

## Credits
Data: Choi, M., Medical Cost Personal Datasets, Kaggle; accompanies Brett Lantz, Machine Learning with R.
Libraries: pandas, matplotlib. Code and log drafted with help from Claude (Anthropic).
