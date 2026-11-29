# STAT 4255 Course Project — Predicting Supermarket Price Sensitivity in Chicago

Jacob Schlessel and Sahil Patel. Report due Wednesday, December 16, 2026.

## Layout

| Path | Contents |
|---|---|
| `data/raw/movement/` | 28 Dominick's movement files (CSV in zip), from the Kilts Center |
| `data/raw/upc/` | UPC description files per category |
| `data/raw/demo/`, `data/raw/ccount/` | Store demographics and customer counts (Stata) |
| `data/docs/` | Kilts data manual and codebook |
| `data/work/` | Unzipped `demo.dta` and `ccount.dta` |
| `data/processed/` | `elasticities.csv` (stage 1), `store_features.csv`, `first_stage_log.csv` |
| `code/` | `01_first_stage.py`, `02_store_features.py`, `03_second_stage.py` (tuning), `04_evaluate_test.py` (one-time test evaluation) |
| `results/` | Model comparisons, tuning grids, predictions, coefficients, `info.json` |
| `report/report.qmd` | Report source; `report/report.pdf` is the rendered PDF |

Data source: https://www.chicagobooth.edu/research/kilts/research-data/dominicks
(The raw data is about 1 GB zipped, so submit this link rather than the files.)

## Reproduce (run from this folder)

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
