# nd588 Project 4 — Model Salary Data with Linear Regression

**Program:** Udacity MS in AI (Woolf University) — `nd588` Statistics for Data Analysis  
**Author:** Hemanth Reganti

## Overview
Multiple linear regression analysis of tech employee compensation (`salary_data.csv`, `375` raw rows → `373` clean records after dropping 2 completely blank rows) using `statsmodels` OLS, backward feature selection, 95% confidence intervals, and residual diagnostics.

## Key Statistical Findings
- **Exploratory Analysis:** Salary spans `$350–$250,000` (mean `$100,577`, median `$95,000`); strong linear link with Years of Experience (`r = +0.9303`) and monotonic rise by Education (Bachelor's `$74.8k` → Master's `$129.8k` → PhD `$157.8k`).
- **Feature Selection:** Dropped 3 non-significant predictors (`is_analyst p=0.933`, `is_engineer p=0.508`, `is_junior p=0.068`), retaining 7 statistically significant predictors (`p < 0.02`).
- **Reduced OLS Fit:** `R² = 0.9145`, `Adjusted R² = 0.9128`, `F = 557.44` (`p = 1.46e-190`), `RMSE = $14,089.87`, `MAE = $9,601.64`.
- **Key Effects (95% CI):** Years of Experience `+$5,104/yr` (`[$4,756, $5,453]`, `p=5.3e-96`); PhD vs. Bachelor's `+$23,081` (`[$17,652, $28,510]`, `p=1.3e-15`); Senior title `+$14,446` (`[$10,867, $18,026]`).
- **Prediction & Residual:** Male, 5 yrs experience, Senior Engineer, Bachelor's → predicted `$76,359.11`; actual `$110,000` → residual `+$33,640.89`.

## Deliverables
- `Model_Salary_Data_Linear_Regression.pptx` / `.pdf` — 6-slide presentation
- `salary_prediction_project.ipynb` / `.html` — Live-executed notebook (44 cells, 0 errors)
- `salary_data.csv` — Source dataset
