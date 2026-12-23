# AI Ethics for Personalized Budget Prediction (IDOOU) - Udacity nd7999 graded project

Fairness audit and bias mitigation for a budget predictor (budget >= \$300) used by the IDOOU activity-recommender app, built with IBM AIF360, scikit-learn and permutation importance.

**Question:** are users with a Bachelor's/Master's degree (privileged) systematically predicted a higher budget than high-school graduates (unprivileged)?

## Data
- Synthetic UX-study data, 300,000 rows; 156,317 remain after removing NAs; 103,459 after keeping only high-school graduates and Bachelor's/Master's holders (76,981 privileged, 26,478 unprivileged).
- Split 50/30/20 (seed 42): train 51,729, validation 31,038, test 20,692.
- Dataset bias: statistical parity difference -0.9837, disparate impact 0.0089 (P(budget >= 300) = 0.9925 vs 0.0088).

## Results (held-out test set)
| Metric (test set, threshold 0.5) | Gaussian NB before | Gaussian NB after | Logistic Regression before | Logistic Regression after |
|---|---|---|---|---|
| Accuracy | 0.9970 | 0.9913 | 0.9976 | 0.9913 |
| Balanced accuracy | 0.9965 | 0.9831 | 0.9980 | 0.9831 |
| Average odds difference (ideal 0) | -0.4679 | -0.0111 | -0.5278 | -0.0111 |
| Statistical parity difference (ideal 0) | -0.9890 | -0.9522 | -0.9934 | -0.9522 |
| Equal opportunity difference (ideal 0) | -0.8837 | 0.0000 | -1.0000 | 0.0000 |
| Theil index (ideal 0) | 0.0023 | 0.0033 | 0.0022 | 0.0033 |
| Disparate impact (ideal 1) | 0.0044 | 0.0415 | 0.0000 | 0.0415 |
| TP / FP / FN / TN | 15300 / 24 / 38 / 5330 | 15338 / 181 / 0 / 5173 | 15295 / 6 / 43 / 5348 | 15338 / 181 / 0 / 5173 |

Mitigation: AIF360 **Reweighing** (pre-processing, fitted on the training split only). Three of four fairness metrics (average odds difference, equal opportunity difference, Theil index) are inside their ideal range after mitigation; **statistical parity difference (-0.9522) and disparate impact (0.0415) are still far from ideal** because the real budget rates differ by group in the data. Balanced accuracy stays at 0.9831. Logistic Regression is the chosen model. Permutation importance after mitigation: Age 0.4821, Education Level 0.0000, Gender 0.0000 - the mitigated model has become an age-based rule, which is an ethical risk documented in the model card. An alternative (Reject Option Classification targeting statistical parity) reached SPD 0.0066 only by collapsing accuracy to 0.7462 (balanced accuracy 0.5095).

## Files
- `AI Ethics Project -- STARTER.ipynb` - fully executed notebook (all answers quote the computed numbers)
- `model_card.html` - self-contained model card (plots embedded)
- `*.png` - 15 plots at 200 dpi (representation, correlation, confusion matrices, fairness metrics, permutation importance, cohort analyses, pipeline diagram)

## Reproduce
Python 3.13, `pip install aif360 scikit-learn pandas numpy matplotlib seaborn jupyter nbconvert nbformat ipykernel joblib`; place `udacity_ai_ethics_project_data.csv` next to the notebook (not included, 17.3 MB, provided by Udacity) and run `jupyter nbconvert --to notebook --execute "AI Ethics Project -- STARTER.ipynb"`.
