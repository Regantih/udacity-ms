# nd588 Project 2 — Calculate Basketball Scoring Probabilities

**Program:** Udacity MS in AI (Woolf University) — `nd588` Statistics for Data Analysis  
**Author:** Hemanth Reganti

## Overview
Empirical, joint, Binomial, forward conditional, and retrospective Bayesian probability analysis of Stephen Curry's 2022–23 NBA regular-season shot dataset (`N = 1,434` shots across `69` games).

## Attempt 2 updates
Attempt 1 did not pass two specifications. The rebuilt deck adds:

- **Probabilities:** exactly 3 makes in the next 4 shots, `n = 4`, `k = 3`, `p = 703/1434 ≈ 0.490237`, `P(X = 3) = C(4, 3) × p³ × (1 − p)¹ = 24.02%`. Exactly 3 of 4 is not 3 in a row because `C(4, 3) = 4` orderings contain 3 makes and 1 miss; `p³ = 11.78%`.
- **Probabilities:** exactly 4 three-pointers in the next 5 shots. Success is the shot being a three-pointer, not a make. `n = 5`, `k = 4`, `p = 786/1434 ≈ 0.548117`, `P(X = 4) = C(5, 4) × p⁴ × (1 − p)¹ = 20.39%`.
- **Probabilities:** the Binomial(`n = 10`, `p = 0.490`) chart is kept, with a binomial-assumptions note. `p` is not truly constant (`54.71%` leading vs `43.26%` trailing/tied; `67.6%` at the rim vs `36.4%` from deep), and defense, fatigue, and shot selection can break independence.
- **Conditional Probabilities - Future:** `P(Make | 2-pointer) = 374/648 = 57.72%` and `P(Make | 3-pointer) = 329/786 = 41.86%` are kept. Added `P(Team had the lead | shot is a 3-pointer) = 388/786 = 49.36%` and `P(Team had the lead | shot is a 2-pointer) = 334/648 = 51.54%`, from `pandas.crosstab(shot_type, lead, normalize='index')`. The condition is shot type, so the denominator is 786 or 648.
- **Conditional Probabilities - Retrospective:** `P(Leading | Make) = P(Make | Leading) × P(Leading) / P(Make) = (54.71% × 50.35%) / 49.02% = 56.19%`.

## Key Statistical Findings
- **Overall Shooting:** `703` makes (`49.02%`), `731` misses (`50.98%`), `1,735` FG points, `E[Pts] = 1.210` pts/shot.
- **2-Point vs. 3-Point:** 2-pt `374/648` (`57.72%`); 3-pt `329/786` (`41.86%`).
- **Leading:** `P(Leading) = 722/1434 = 50.35%`; `P(Make | Leading) = 395/722 = 54.71%`.

## Deliverables
- `Calculate_Basketball_Scoring_Probabilities.pptx` / `.pdf` — 6-slide presentation
- `basketball_probabilities_analysis.ipynb` / `.html` — companion analysis notebook
- `stephen_curry_shots_2023.csv` — source dataset
- `build_p2_attempt2.py` — Attempt 2 deck builder
- `verify_attempt2.py` — dataset cross-check for the Attempt 2 probabilities
- `attempt1_backup/` — Attempt 1 PDF, deck, notebook, and build script
