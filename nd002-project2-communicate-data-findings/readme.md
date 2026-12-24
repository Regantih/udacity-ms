# Communicate Data Findings: What Drives Fuel Economy?

**Author:** Hemanth Reganti
**Udacity Data Analyst Nanodegree (nd002), Project 2 - Communicate Data Findings**

## Dataset

This project uses the **fuel economy dataset** provided in Udacity's Data Visualization course (`fuel_econ.csv`). It
contains **3,929 vehicle models** from model years **2013-2018** with 20 attributes, including manufacturer, vehicle class,
drive type, transmission, fuel type, engine displacement, number of cylinders, city/highway/combined fuel economy (MPG) and
CO2 tailpipe emissions (g/mile).

Wrangling performed before exploration:

* The dataset had no missing values and no duplicate rows.
* One row had a transmission label (`Automatic (A1)`) stored in the `drive` column; it was set to missing.
* The 27 detailed transmission labels were grouped into a new `trans_type` column (Manual / Automatic).
* `VClass` (vehicle class) was converted to an ordered categorical (Minicompact < Subcompact < Compact < Midsize < Large).

## Summary of Findings

The main feature of interest was **combined fuel economy (`comb`)**.

* Combined fuel economy is **right-skewed**, ranging from about 12.8 to 57.8 MPG with a median of **24 MPG**. A log
  transformation makes the distribution nearly symmetric (skewness falls from about 1.03 to about 0.13).
* **Engine size** is the strongest factor: engine displacement correlates about **-0.76** with combined MPG (about -0.83
  with log MPG), and median MPG falls steadily as the number of cylinders increases (over 35 MPG for 2-3 cylinders, under
  16 MPG for 12 cylinders).
* Fuel economy and **CO2 emissions** are strongly negatively related (correlation about -0.93).
* **Vehicle class** shows a surprising, non-monotonic pattern: compact (median about 26.5 MPG) and midsize (about 25.5 MPG)
  cars are more efficient than minicompact (about 22.1 MPG) and subcompact (about 23.0 MPG) cars. This is largely explained
  by engine size: minicompact cars have a median displacement of about 3.4 L versus about 2.0 L for compact cars, and
  rear-wheel drive is common in the smallest classes.
* **Drive type**: front-wheel-drive models have the highest median fuel economy (about 29.0 MPG), compared with about
  21-22 MPG for rear-, all- and four-wheel-drive models.
* Manual transmissions have a slightly higher median MPG than automatics (about 25.8 vs 23.5), mainly because manuals are
  more common on small-engine vehicles. Diesel vehicles have the highest median MPG by fuel type (about 32.4).
* Average combined fuel economy rose modestly from about 24.0 MPG (2013) to about 25.5 MPG (2018).

## Key Insights for Presentation

The presentation focuses on one main thread: **engine size is the dominant factor behind fuel economy, and it also explains
the surprising vehicle-class pattern**.

1. Introduce the distribution of combined fuel economy (histogram with median line).
2. Show the strong negative relationship between engine displacement and fuel economy (scatter plot with trend line).
3. Present the vehicle-class surprise (box plot of MPG by vehicle class, ordered by size).
4. Explain it by comparing median engine size and median MPG by vehicle class (side-by-side bar charts).
5. Close with drive type (horizontal bar chart of median MPG, front-wheel drive highlighted).

Design changes from exploration to explanation: plots use larger fonts for slides, vehicle class labels are shortened,
values are annotated directly on bars, and front-wheel drive is highlighted in an accent colour. Multivariate plots and
secondary variables (transmission, fuel type, model year) were left out of the slide deck to keep the story focused.

## Files

| File | Description |
|---|---|
| `Part_I_exploration_template.ipynb` / `.html` | Exploratory analysis (univariate, bivariate, multivariate) |
| `Part_II_slide_deck_template.ipynb` / `.html` / `.slides.html` | Explanatory slide deck |
| `fuel_econ.csv` | Dataset |
| `readme.md` | This summary |

Regenerate the slides with:

```
jupyter nbconvert Part_II_slide_deck_template.ipynb --to slides --no-input
```
