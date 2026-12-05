# Predicting Supermarket Price Sensitivity

How much does price sensitivity differ across the stores and product categories of a grocery chain, and can the demographics of a store's neighborhood explain those differences? A two stage statistical learning study on **175 million weekly sales records** from 83 Chicago supermarkets.

Built with Jacob Schlessel for STAT 4255 (Introduction to Statistical Learning) at the University of Connecticut, Fall 2026. **[Read the full report (PDF)](report/report.pdf)**

## The question

Price sensitivity is measured by the price elasticity: the approximate percent change in units sold for a 1% price increase. More negative means customers react more strongly to price. A pricing team wants to know two things:

1. **Stores.** Do some stores have more price sensitive shoppers than others, and can neighborhood demographics predict which ones?
2. **Categories.** How much does sensitivity vary by product category, and do demographics matter differently for different categories?

## Data

* **Sales**: Dominick's Finer Foods scanner data from the Kilts Center at Chicago Booth, 175.5 million weekly store and product records across 28 categories (1989 to 1997)
* **Stores**: 1990 census demographics for each store's neighborhood (income, education, home values, household size, age, employment, car ownership, shopping habits) plus store traffic and distance to competitors, 42 features in all

## Approach

**Stage 1: estimate an elasticity for every store and category.** For each of 2,588 store and category pairs, a least squares regression of log units sold on log unit price with product fixed effects, quarter fixed effects and a promotion flag, with standard errors clustered by week (verified against `statsmodels` to six decimals). After filtering pairs with too little price variation or too few weeks and keeping stores with census data, 2,311 elasticities remain, each with its own standard error.

**Stage 2: predict those elasticities from store characteristics.** Linear regression, ridge, lasso (including a version with every category x demographic interaction), principal components regression, random forests and gradient boosting. Each estimate is weighted by its precision plus the true between store variance of its category, so a few very precise estimates cannot dominate. Pair level models are tuned with 5 fold cross validation **grouped by store** (pairs from one store share every predictor, so an ordinary split would leak), the store index with 10 fold cross validation repeated five times, and every weight, mean and scaler is rebuilt inside each training fold. 17 stores (20%) are held out and scored exactly once after tuning is frozen; a lock file stops the test evaluation from being rerun.

Two targets are modeled:

* **Store index**: a weighted average of each store's deviations from the category means, a single "how price sensitive is this store" score (98% of its spread is real signal rather than estimation noise)
* **Store x category**: every individual elasticity, after removing the category average

## Results

![Elasticity by category](figures/category_elasticities.png)

**Category is the biggest driver.** Every category has a negative median elasticity, from about -3.8 for bathroom tissue to about -0.7 for cigarettes, and category alone explains about 90% of the variation. Paper goods, laundry detergent and frozen entrees are the most price sensitive; cigarettes, bath soap and personal care the least.

![Store index by location and home value](figures/store_index.png)

**Stores differ in a stable way that demographics partly explain.** On the held out stores:

| Store index model | CV RMSE | Test RMSE | Test R² |
|---|---|---|---|
| Mean only (baseline) | 0.128 | 0.148 | 0% |
| Linear regression | 0.127 | 0.132 | 21% |
| Ridge | 0.083 | 0.107 | 48% |
| **Lasso (selected by CV)** | **0.077** | 0.114 | **41%** (95% CI 9% to 67%) |
| Principal components regression | 0.086 | 0.098 | 56% |
| Random forest | 0.088 | 0.108 | 46% |
| Boosting | 0.094 | 0.116 | 38% |

Stores in neighborhoods with more expensive homes and more educated, higher income residents are less price sensitive, while busier stores are more price sensitive.

| Store x category model | CV RMSE | Test RMSE | Test R² beyond category means |
|---|---|---|---|
| Category means only (baseline) | 0.220 | 0.239 | 0% |
| Linear regression | 0.239 | 0.229 | 8% |
| Lasso | 0.193 | 0.219 | 15% |
| **Lasso + category interactions (selected by CV)** | **0.180** | **0.205** | **26%** (95% CI 15% to 37%) |
| Random forest | 0.188 | 0.207 | 24% |
| Boosting | 0.191 | 0.211 | 22% |

![Model comparison](figures/model_comparison.png)

## Takeaways

* **Set price sensitivity mainly by category, then adjust by store** using a few neighborhood variables like home values and store traffic.
* **Simple, regularized models won.** The lasso had the lowest cross validated error in both analyses and keeps only a handful of the 42 correlated predictors, which matters with only 66 training stores. Random forests and boosting did not beat it.
* **The model was chosen by cross validation, not by the test set.** Ridge, PCR and the random forest happened to score better on the 17 test stores, but those differences sit inside a wide bootstrap interval, and picking a model by its test score would defeat the purpose of holding stores out.
* **Know the noise floor.** Part of the remaining error is stage 1 estimation noise that no model could remove (dashed line in the chart above), so the honest ceiling on accuracy is well below 100%.

Limitations: some price changes may respond to demand and bias the elasticities, there are only 17 test stores, and the census is from a single year while sales span almost eight. A hierarchical model that fits both stages together is the natural next step.

## Tech

Python (pandas, NumPy, scikit-learn), fixed effects regression with clustered standard errors, grouped cross validation, bootstrap confidence intervals, Quarto for a fully reproducible report where every number in the text is computed from the results files.

## Layout

| Path | Contents |
|---|---|
| `data/raw/movement/` | 28 Dominick's movement files (CSV in zip), from the Kilts Center |
| `data/raw/upc/` | UPC description files per category (optional; not used by the code) |
| `data/raw/demo/`, `data/raw/ccount/` | Store demographics and customer counts (Stata) |
| `data/docs/` | Kilts data manual and codebook |
| `data/work/` | Unzipped `demo.dta` and `ccount.dta` |
| `data/processed/` | `elasticities.csv` (stage 1), `store_features.csv`, `first_stage_log.csv` |
| `code/` | `01_first_stage.py`, `02_store_features.py`, `03_second_stage.py` (tuning), `04_evaluate_test.py` (one-time test evaluation) |
| `results/` | Model comparisons, tuning grids, predictions, coefficients, `info.json` |
| `report/report.qmd` | Report source; `report/report.pdf` is the rendered PDF |
| `figures/` | Charts used in this README, produced by the report code |

## Getting the data

The raw Dominick's files (about 900 MB zipped) are too large to include. **You only need them to rerun the full pipeline.** To just re-render the report, skip this section: everything the report reads (`data/processed/`, `data/work/demo.dta`, `results/`) is already in the repo.

To rerun everything, download these 30 files from the [Kilts Center Dominick's page](https://www.chicagobooth.edu/research/kilts/research-data/dominicks), under **"Download Table and Data"**:

* **Movement files (28 zips) → `data/raw/movement/`.** For each category, use the link in the **"Movement .csv File"** column, not the plain "Movement" column next to it. The plain link is the SAS version, has the same file name, and cannot be read by the code. Download all 28 categories with a CSV file: Analgesics, Bath Soap, Beer, Bottled Juices, Cereals, Cheeses, Cigarettes, Cookies, Crackers, Canned Soup, Dish Detergent, Front-end-candies, Frozen Dinners, Frozen Entrees, Frozen Juices, Fabric Softeners, Grooming Products, Laundry Detergents, Oatmeal, Paper Towels, Soft Drinks, Shampoos, Snack Crackers, Soaps, Toothbrushes, Canned Tuna, Toothpastes and Bathroom Tissues. Skip Refrigerated Juices, which has no CSV version. Keep the file names as downloaded (`wana_csv.zip`, `wbat.zip`, …, `wtti.zip`) and do not unzip them; the code reads them zipped.
* **Store demographics → `data/raw/demo/demo_stata.zip`.** The Stata version of the demographics file.
* **Customer counts → `data/raw/ccount/ccount_stata.zip`.** The Stata version of the customer count file.
* **UPC files are not needed.** They only describe products, and no script reads them.

The folders should then look like this:

```
data/raw/
├── movement/   wana_csv.zip, wbat.zip, wber.zip, ... wtti.zip   (28 files)
├── demo/       demo_stata.zip
└── ccount/     ccount_stata.zip
```

Or download all 30 files at once from this folder (links checked December 2026):

```bash
B=https://www.chicagobooth.edu/-/media/enterprise/centers/kilts/datasets/dominicks-dataset/movement_csv-files
mkdir -p data/raw/movement data/raw/demo data/raw/ccount
for c in ana bat ber bjc cer che cig coo cra cso did fec frd fre frj fsf gro lnd oat ptw sdr sha sna soa tbr tna tpa tti; do
  f=w$c.zip; [ "$c" = ana ] && f=wana_csv.zip
  curl -fL -o "data/raw/movement/$f" "$B/$f"
done
D=https://www.chicagobooth.edu/boothsitecore/docs/dff/store-demos-customer-count
curl -fL -o data/raw/demo/demo_stata.zip "$D/demo_stata.zip"
curl -fL -o data/raw/ccount/ccount_stata.zip "$D/ccount_stata.zip"
```

## Reproduce (run from this folder)

**Before rerunning from scratch, delete `results/test_evaluation.lock`.** The repo includes the lock from our one test evaluation, and `04_evaluate_test.py` refuses to run while it exists.

```bash
# Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PY="$(command -v python)"  # full path; Quarto needs it in QUARTO_PYTHON
# Unzip the demographics and customer count files
mkdir -p data/work
unzip -o data/raw/demo/demo_stata.zip -d data/work
unzip -o data/raw/ccount/ccount_stata.zip -d data/work
# Stage 1: one run per category (the slowest step; categories can also be run in parallel)
mkdir -p data/processed/parts
for c in ana bat ber bjc cer che cig coo cra cso did fec frd fre frj fsf gro lnd oat ptw sdr sha sna soa tbr tna tpa tti; do
  "$PY" code/01_first_stage.py data/raw/movement data/processed/parts $c
done
"$PY" -c "import pandas as pd, glob; pd.concat(map(pd.read_csv, sorted(glob.glob('data/processed/parts/fs_*.csv')))).to_csv('data/processed/elasticities.csv', index=False); pd.concat(map(pd.read_csv, sorted(glob.glob('data/processed/parts/log_*.csv')))).to_csv('data/processed/first_stage_log.csv', index=False)"
# Store features
"$PY" code/02_store_features.py data/work/demo.dta data/work/ccount.dta data/processed/store_features.csv
# Stage 2a: tune all models with cross-validation on the training stores (about 20 minutes)
"$PY" code/03_second_stage.py .
# Stage 2b: score the held-out test stores ONCE (refuses to run again while
# results/test_evaluation.lock exists)
"$PY" code/04_evaluate_test.py .
# Report
cd report && QUARTO_PYTHON="$PY" quarto render report.qmd --to pdf
```

All random steps use seed 4255.

## Data credit

Dominick's Finer Foods data courtesy of the James M. Kilts Center for Marketing, University of Chicago Booth School of Business.
