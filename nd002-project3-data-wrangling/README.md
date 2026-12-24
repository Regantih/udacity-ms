# Project 3 - Real World Data Wrangling with Python: CO2 Emissions per Capita and Life Expectancy

**Author:** Hemanth Reganti
**Udacity Data Analyst Nanodegree (nd002, v14.0.11), Core: Applied Data Analytics**

## Overview

Research question: **How is CO2 emissions per capita associated with life expectancy across countries between 1990 and 2022,
and does this relationship differ by World Bank income group?**

## Data gathering (two different programmatic methods)

| Dataset | Source | Method |
|---|---|---|
| CO2 emissions per capita by country and year | [Our World in Data Grapher](https://ourworldindata.org/grapher/co-emissions-per-capita) | Programmatic file download (`requests.get`) |
| Life expectancy at birth (SP.DYN.LE00.IN), 1990-2022, plus country metadata (region, income group) | [World Bank Indicators API](https://api.worldbank.org/v2/) | API access (`requests.get`, JSON) |

## Issues assessed and cleaned

* **Quality 1:** regional/income aggregates mixed with country records in both datasets - removed.
* **Quality 2:** trailing whitespace in World Bank region names, and World Bank years stored as strings - stripped and converted to int.
* **Tidiness 1:** nested World Bank JSON flattened into unclear column names with redundant columns - dropped and renamed to snake_case.
* **Tidiness 2:** country region and income group stored in a separate metadata table - merged into the observations.

Each cleaning step is validated with `assert` checks. The cleaned tables are combined on `iso_code` + `year`
(6,719 country-year rows, 204 countries, no missing values).

## Key findings

* In 2022, countries with higher CO2 emissions per capita tend to have higher life expectancy (correlation about 0.45;
  about 0.73 using log10 emissions per capita).
* The relationship follows an income gradient: median 2022 life expectancy rises from about 63 years (low income) to about
  81 years (high income), alongside median emissions per capita from about 0.2 to about 6.8 tonnes.
* Median life expectancy rose in every income group from 1990 to 2022, with the largest gains in low-income countries.
* Within income groups the correlation is weaker, so much of the overall association reflects differences between income
  groups. The association does not imply that emissions cause longer lives.

## Files

| File | Description |
|---|---|
| `data_wrangling_project_starter.ipynb` | Executed project notebook (official Udacity starter, completed) |
| `data_wrangling_project_starter.html` | HTML export |
| `data/raw/` | Raw datasets as downloaded (OWID CSV, World Bank JSON responses) |
| `data/clean/` | Cleaned OWID, cleaned World Bank, and combined datasets |

The notebook downloads fresh copies of the raw data when run with internet access.

## Requirements

Python 3, pandas, numpy, requests, matplotlib, seaborn, jupyter/nbconvert.
