# nd588 Project 3 — Analyze A/B Test Results

**Program:** Udacity MS in AI (Woolf University) — `nd588` Statistics for Data Analysis  
**Author:** Hemanth Reganti

## Overview
End-to-end A/B test evaluation on `ab_data.csv` (`N = 69,889` visitors across US, UK, and CA) using descriptive probabilities, 500-trial null hypothesis simulation, parametric two-sample Z-test, and `statsmodels` logistic regression with country interaction terms.

## Key Statistical Findings
- **Experiment Setup:** `35,211` Treatment (50.38%) vs. `34,678` Control (49.62%); 0 missing values; US `48,850` (69.9%), UK `17,551` (25.1%), CA `3,488` (5.0%).
- **Conversion Rates:** Treatment `15.53%` vs. Control `10.53%` — observed lift **`+5.01` percentage points** (**`+47.57%` relative lift**), consistent across US (+5.05 pp), UK (+4.71 pp), and CA (+5.95 pp).
- **Hypothesis Test:** Simulated one-sided `p = 0.0000` (0/500 null trials exceeded `+0.0501`); `statsmodels` Z-test `z = 19.65`, `p = 3.05e-86`.
- **Logistic Regression:** `ab_page` coef `+0.4466` (Odds Ratio `1.563×`, `p = 5.67e-85`); country main effects and `ab_page × country` interactions are non-significant (`p > 0.28`). **Recommendation: Launch Treatment globally.**

## Deliverables
- `Analyze_AB_Test_Results.pptx` / `.pdf` — 6-slide presentation
- `analyze_ab_test_results_project.ipynb` / `.html` — Live-executed notebook (61 cells, 0 errors)
- `ab_data.csv` — Source dataset
