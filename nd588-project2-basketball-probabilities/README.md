# nd588 Project 2 — Calculate Basketball Scoring Probabilities

**Program:** Udacity MS in AI (Woolf University) — `nd588` Statistics for Data Analysis  
**Author:** Hemanth Reganti

## Overview
Empirical, joint, Binomial, forward conditional, and retrospective Bayesian probability analysis of Stephen Curry's 2022–23 NBA regular-season shot dataset (`N = 1,434` shots across `69` games).

## Key Statistical Findings
- **Overall Shooting:** `703` makes (`49.02%`), `731` misses (`50.98%`), `1,735` FG points, `E[Pts] = 1.210` pts/shot.
- **2-Point vs. 3-Point:** 2-pt `374/648` (`57.72%`, `E[Pts] = 1.154`, avg `8.2 ft`); 3-pt `329/786` (`41.86%`, `E[Pts] = 1.256`, avg `26.8 ft`).
- **Joint & Binomial:** `P(Make ∩ 2-pt) = 26.08%`, `P(Make ∩ 3-pt) = 22.94%`; `P(2 in a row) = 24.03%`, `P(3 in a row) = 11.78%`; `Binomial(n=10, p=0.4902)` yields `P(X=5) = 24.56%`, `P(X≥5) = 59.88%`, `P(X≥7) = 15.63%`.
- **Conditional — Future:** `P(Make | Leading) = 54.71%` vs. `P(Make | Trailing/Tied) = 43.26%` (+11.45 pp); sequential `P(Make_t | Make_{t-1}) = 47.57%` vs. `P(Make_t | Miss_{t-1}) = 50.73%` (no hot-hand boost).
- **Conditional — Retrospective (Bayes' Theorem):** `P(3-pt | Make) = 46.80%` (vs. `54.81%` prior), `P(2-pt | Make) = 53.20%`, `P(3-pt | Miss) = 62.52%`, `P(Leading | Make) = 56.19%` (all verified to machine precision).

## Deliverables
- `Calculate_Basketball_Scoring_Probabilities.pptx` / `.pdf` — 6-slide presentation
- `basketball_probabilities_analysis.ipynb` / `.html` — Live-executed companion analysis notebook (14 cells, 0 errors)
- `stephen_curry_shots_2023.csv` — Source dataset
