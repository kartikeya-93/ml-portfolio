# Project 04 · E-commerce Repeat Purchases

Can we predict which existing customers will place another order within 30 days using their purchase history at the time of prediction? This project compares logistic regression with a recency baseline on later scoring dates.

## Source data and setup

The source is Daqing Chen’s Online Retail dataset, which records invoice line items from a UK-based online retailer. UCI distributes it under CC BY 4.0. [UCI Online Retail dataset](https://doi.org/10.24432/C5BW33)

If the source workbook is missing, download the archive from UCI and extract `Online Retail.xlsx` into `data/raw/`. From the project directory, install the dependencies and open the exploration notebook in JupyterLab.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab notebooks/01_exploration.ipynb
```

## Build the order history

```bash
python src/clean.py
```

The script reads the original workbook and writes one row per qualifying invoice to `data/processed/orders.csv`. A qualifying invoice contains at least one paid merchandise line, a known customer, and a timestamp. The script removes cancellations, exact repeated lines, and shipping or administrative entries. It timestamps each order at its latest retained line and calculates merchandise value in GBP before any later returns.

The current workbook yields **18,402 orders across 4,334 customers** from 391,153 qualifying invoice lines.

## Repeat-purchase analysis

Across 16,697 customer-month observations from April through September 2011, **26.9%** included a repeat order in the next 30 days. The rate was **38.8%** when the last order was less than 30 days before scoring and **14.0%** when it was at least 90 days before scoring.

## Held-out model results

Logistic regression uses time since the last order, lifetime order count within the dataset, and order count and merchandise spend in the last 90 days. It was fitted on April through September cohorts. The baseline ranks customers by how recently they ordered. Both methods were evaluated on the same October and November cohorts.

| Scoring date | Customers | Repeat rate | Average precision (baseline → model) | ROC AUC (baseline → model) |
| --- | ---: | ---: | ---: | ---: |
| 2011-10-01 | 3,613 | 27.0% | 0.346 → **0.546** | 0.642 → **0.717** |
| 2011-11-01 | 3,970 | 33.7% | 0.448 → **0.641** | 0.654 → **0.738** |

The model ranked returning customers better on both scoring dates. These results cover existing customers at one retailer over two holdout months.

```bash
python src/model.py
```

## Workflow

1. Use [01_exploration.ipynb](notebooks/01_exploration.ipynb) to document the source data and check its coverage and quality.
2. Review the rules and audit in [02_cleaning.ipynb](notebooks/02_cleaning.ipynb). The shared implementation is in `src/clean.py`.
3. Use [03_analysis.ipynb](notebooks/03_analysis.ipynb) to explore repeat-purchase rates by scoring month and purchase history and regenerate the [figure](results/figures/repeat_purchase_rates.png).
4. Use [04_modelling.ipynb](notebooks/04_modelling.ipynb) to reproduce and interpret the holdout comparison.

Keep original source files in `data/raw/` and write cleaned outputs to `data/processed/`.
