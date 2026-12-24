# nd588 Project 1 — Describe Health and Sleep Quality Data

**Program:** Udacity MS in AI (Woolf University) — `nd588` Statistics for Data Analysis  
**Author:** Hemanth Reganti

## Overview
Descriptive statistical analysis of the Sleep Health and Lifestyle dataset (`N = 374` individuals, `13` features) covering data quality/demographics, physical activity level, daily steps taken, and resting heart rate distribution.

## Key Statistical Findings
- **Dataset:** 374 individuals (189 Male, 185 Female; ages 27–59, mean 42.18 yrs), 11 occupations, 0 duplicates; 219 `NaN` values in `Sleep Disorder` denote `None` (58.6% None, 20.9% Sleep Apnea, 20.6% Insomnia).
- **Physical Activity Level:** Symmetric (`skewness = +0.074`), mean `59.17 min/day`, median `60.0 min/day`, mode `60 min/day`, SD `20.83 min`, IQR `30.0 min` (5-number summary: `30–45–60–75–90`), 0 outliers.
- **Daily Steps:** Nearly symmetric (`skewness = +0.178`), mean `6,817 steps/day`, median `7,000 steps/day`, mode `8,000 steps/day`, SD `1,618 steps`, IQR `2,400 steps` (5-number summary: `3,000–5,600–7,000–8,000–10,000`), 0 outliers. Strongly correlated with Physical Activity (`r = +0.773`).
- **Heart Rate:** Right-skewed (`skewness = +1.225`), mean `70.17 bpm`, median `70.0 bpm`, mode `68 bpm`, SD `4.14 bpm`, IQR `4.0 bpm` (5-number summary: `65–68–70–72–86`), with **15 high outliers** (`80–86 bpm`, above `78.0 bpm` upper fence) strongly associated with Stress Level (`r = +0.670`) and lower Sleep Quality (`r = -0.660`).

## Deliverables
- `Describe_Health_and_Sleep_Quality_Data.pptx` / `.pdf` — 6-slide presentation
- `sleep_health_analysis.ipynb` / `.html` — Live-executed companion analysis notebook (16 cells, 0 errors)
- `sleep_health_and_lifestyle_dataset-sleep_health_and_lifestyle_dataset.csv` — Source dataset
