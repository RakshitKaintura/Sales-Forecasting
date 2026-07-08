# Sales Forecasting & Demand Intelligence System

## What's in this folder
- **analysis.ipynb** — full notebook covering all 8 tasks (EDA, decomposition, SARIMA/Prophet/XGBoost
  forecasting, category/region forecasting, anomaly detection, product clustering), fully executed
  with outputs visible.
- **train.csv** — the Superstore sales dataset (as required for submission).
- **app.py** — the Streamlit dashboard (Task 7). It reads pre-computed artifacts from `data/` (built
  by the notebook) so it starts instantly instead of retraining models on every page load — the same
  pattern a real production dashboard would use.
- **requirements.txt** — dependencies needed to run the notebook and the app.
- **summary.docx** — the 2-page executive business report (Task 8), written for a non-technical
  audience (Head of Supply Chain / CFO).
- **charts/** — every chart from the notebook, saved as `.png`.
- **data/** — supporting artifacts the notebook generates and `app.py` consumes (cleaned data,
  weekly/monthly aggregates, model comparison table, per-segment forecasts, anomaly report, cluster
  assignments). Re-running `analysis.ipynb` end-to-end regenerates all of these from `train.csv` alone.

## How to run it
1. `pip install -r requirements.txt`
2. Re-run the notebook top-to-bottom if you want to regenerate `data/` and `charts/` from scratch:
   `jupyter nbconvert --to notebook --execute --inplace analysis.ipynb`
3. Launch the dashboard: `streamlit run app.py`

## Deploying the dashboard
Push this folder to a public GitHub repo (with `app.py`, `requirements.txt`, and `data/` all present),
then connect the repo at [share.streamlit.io](https://share.streamlit.io) and point it at `app.py`.
