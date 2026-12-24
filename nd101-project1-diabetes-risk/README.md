# Udacity MS in AI (Woolf) — Deep Learning (`nd101`) Project 1: Diabetes Risk Prediction with PyTorch

End-to-end PyTorch Multi-Layer Perceptron (MLP) diabetes pre-screening classifier built for **UdaciHealth** on the **CDC Diabetes Health Indicators** dataset (50,000 balanced patient survey records, 21 health/lifestyle/demographic features).

## Key Live-Verified Test Results (Test Set, `n = 10,000`, `RANDOM_SEED = 42`)

| Experiment | Val Loss | Loss Gap | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** (`[256, 128, 64]`, no dropout, `lr=0.001`, 80 ep) | 1.8621 | 1.6765 | 0.6786 | 0.6768 | 0.6836 | 0.6802 | 0.7319 |
| **Exp 1a:** Dropout (`p=0.3`) | 0.5196 | 0.0558 | 0.7388 | 0.7219 | 0.7770 | 0.7484 | 0.8094 |
| **Exp 1b:** Dropout (`p=0.5`) | 0.5027 | 0.0079 | 0.7432 | 0.7249 | 0.7840 | 0.7533 | 0.8217 |
| **Exp 2a:** `LR=0.0001` + Dropout `0.3` *(Best Core)* | 0.4960 | 0.0042 | 0.7477 | 0.7271 | 0.7930 | 0.7586 | 0.8255 |
| **Exp 2b:** `LR=0.01` + Dropout `0.3` | 0.5200 | 0.0241 | 0.7421 | 0.7411 | 0.7442 | 0.7426 | 0.8147 |
| **Exp 3a:** Compact `[64, 32]` + Dropout `0.2` (3,521 params) | 0.5003 | 0.0082 | 0.7465 | 0.7241 | 0.7966 | 0.7586 | 0.8231 |
| **Exp 3b:** `[128, 64, 32]` + BatchNorm + Dropout `0.3` + WD | 0.5015 | 0.0088 | 0.7430 | 0.7249 | 0.7832 | 0.7529 | 0.8211 |
| **Stand-Out Combined** (`[64, 32]` + Drop `0.2` + `AdamW` + `ReduceLROnPlateau` + Early Stopping, `t=0.50`) | **0.4935** *(best ep 14)* | **0.004** | **0.7493** | 0.7242 | **0.8054** | **0.7626** | **0.8261** |
| **Stand-Out Combined @ Clinical Threshold (`t=0.40`)** | — | — | 0.7364 | 0.6847 | **0.8762** | **0.7687** | **0.8261** |

### Highlights
- **Zero data leakage:** Stratified 60/20/20 split (30k train / 10k val / 10k test) with `StandardScaler` fitted strictly on training features.
- **>10% relative improvement across key metrics:** Best core experiment improved F1 by **+11.53%**, Recall by **+16.00%**, Accuracy by **+10.18%**, and ROC-AUC by **+12.79%** over Baseline while cutting Validation Loss by **-73.36%**.
- **Clinical Impact:** Validation-selected screening threshold (`t = 0.40`) on the Combined Optimized model reduced Test False Negatives from **1,582** (Baseline @ 0.50) down to **619** (-60.9% fewer missed diabetic patients) at **87.62% Recall** and **0.7687 F1**.
- **Imbalanced (~14% CDC prevalence) Deployment Study:** Demonstrated `BCEWithLogitsLoss(pos_weight=6.15)` lifting Recall from `0.1734` (unweighted) to **`0.8549`** and F1 from `0.2673` to **`0.4379`** at ~14% prevalence.

## Files
- `diabetes_prediction_mlp.ipynb` — Fully executed notebook (107 cells, 37 code cells, 0 errors, 8 inline visualizations)
- `report.html` — Rendered HTML report exported via `jupyter nbconvert`
- `requirements.txt` — Python dependencies
