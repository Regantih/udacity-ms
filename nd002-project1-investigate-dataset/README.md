# Project 1 - Investigate a Dataset: TMDb Movie Data

**Author:** Hemanth Reganti
**Udacity Data Analyst Nanodegree (nd002, v14.0.11), Core: Applied Data Analytics**

## Overview

This project investigates the Udacity TMDb movie dataset (`tmdb-movies.csv`, 10,866 movies released 1960-2015) and answers
three research questions:

1. Which movie characteristics are associated with higher inflation-adjusted revenue?
2. Which genres are the most profitable?
3. How have movie budgets, revenues, runtimes and production volume changed over time?

## Key findings

* Budget is the characteristic most strongly associated with revenue (log-log correlation about 0.65). Median revenue rises
  from about $11M in the lowest budget quartile to about $218M in the highest (2010 USD).
* Animation has the highest median profit (about $122M), followed by Adventure, Family and Fantasy; Drama and Documentary
  have the lowest.
* The number of movies per decade grew about tenfold from the 1960s to the 2000s, and median runtime fell from about
  128 minutes (1960s) to about 105 minutes (later decades).
* All results are associations; **correlation does not imply causation** (see the Limitations section of the notebook).

## Data wrangling

* Removed 1 duplicate row (TEKKEN).
* Converted `release_date` to datetime and corrected 331 dates from 1960-1968 that pandas parsed as 2060-2068.
* Replaced placeholder zeros in budget, revenue and runtime with NaN; financial questions use the 3,854 movies with known
  inflation-adjusted budget and revenue.
* Added `profit_adj`, `primary_genre` and `decade`.

## Files

| File | Description |
|---|---|
| `Investigate_a_Dataset.ipynb` | Executed analysis notebook |
| `Investigate_a_Dataset.html` | HTML export of the executed notebook |
| `tmdb-movies.csv` | Dataset (Udacity) |

## Requirements

Python 3, pandas, numpy, matplotlib, seaborn, jupyter/nbconvert.

```
jupyter nbconvert --to notebook --execute --inplace Investigate_a_Dataset.ipynb
```
