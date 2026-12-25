# Project notes: Cameroon famine forecasting (CSML 2026)

Last updated: 25 Dec 2026

## Goal

For each Cameroon area and target month in `tasks_CM.csv`, predict the **IPC phase (1–5)** that FEWS NET will record as the current situation, as **probabilities p1–p5**.

- Target months: Oct 2025, Feb 2026, Jun 2026, Oct 2026
- Lead times: 1–4 months ahead of each target

The full rules are in Asim's repo: `D:\Masters\RPTU\Studies\Sem 3\Project\Asim\rptu-csml-2026\Asim\README.md`. Check there first.

## Key rules

- **Training cutoff: 31 Dec 2024.** Everything used to fit, tune or select the model (labels and inputs) must be about periods up to this date.
- **Input cutoff: each task's `forecast_date`.** Example: for forecast_date 2025-07-01, inputs may only cover periods up to 30 Jun 2025.
- Use data as it was at the time. If a series was revised or imputed later (e.g. RTFP prices), say so under `notes` in `model.yaml`.
- `truth_train` ends in Oct 2024. FEWS NET published nothing between Oct 2024 and Oct 2025.

## What to submit

- `forecasts.csv`: exactly 8 columns, `forecast_date, fnid, target_month, p1..p5`. One row per task, and each row sums to 1. Never use a probability of exactly 0 (scores are floored at 0.001).
- `model.yaml`: team, data_sources, method, uses_fewsnet_projections, notes.
- Check the file with `python validate_submission.py forecasts.csv tasks.csv`.

## Scoring

- Main metric: **ranked probability score (RPS)**. Also log score and Brier score for Phase 3+. Lower is better for all three.
- Baselines: Persistence (0.8 on the last phase, 0.1 on each neighbour), Climatology, FEWS NET ML2 projections.
- Skill vs persistence = 1 − (our score ÷ persistence score). Above 0 means we beat persistence.

## Data in this repo

| File | What it is |
| --- | --- |
| `ASIM_DATA/tasks_CM.csv` | 1,536 Cameroon forecast tasks |
| `ASIM_DATA/truth_train_CM.csv` | 1,440 FEWS NET training labels (from 2020) |
| `WorldBankDataset - CMR_RTFP_mkt_2007_2026-12-14.csv` | World Bank real-time food prices by market, 2007–2026 (27 MB) |
| `ASIM_DATA/Forecast Submission Standard.pdf` | Partial copy of the rules (no cutoffs) |
| `ASIM_DATA/Data_Cleaning_Exploration_and_Country_Selection.ipynb` | Asim's data cleaning and country selection |
| `Cameroon_context.ipynb`, `EDA.ipynb`, `EDA_COUNTRY_LEVEL.ipynb` | Our EDA notebooks |

- The `.gitignore` blocks `*.csv`. Add data files with `git add -f <file>`, then push normally. Never use `git push --force`.
- `origin` = our fork (ParthSalat47). `upstream` = Aditya's repo (adi2197/rptu-csml-2026_Famine_Prediction).

## Price features (build_price_features.py → price_features_CM.csv)

What it does:
1. Uses only the prices that were actually collected.
2. Drops recording errors.
3. Compares each market with its own earlier prices.
4. Takes each region's median change.
5. Builds the cutoff in, so each row uses only prices up to its own month.

Why use a basket (of food items) instead of one column per item:

1. Fewer features: two columns instead of a dozen, which matters with only about 1,440 labelled area-rounds.
2. Less noise: one market's odd price for one item barely moves the average.
3. Fewer gaps: if an item wasn't recorded that month, the basket uses the items that were. That's why maize can be patchy and the basket still has no empty rows. Regions with no market data that month are also filled with the national value: about 40–47% of basket rows (385 of 1,050 rows have `n_markets = 0`). The `_from_national` columns flag these rows, so the model can use them as features, or we can drop regions with very few markets.

## Progress log

- **Before 23 Dec:** initial EDA and data cleaning for Cameroon (commit 953a0d4).
- **23 Dec:** pushed `tasks_CM.csv` and `truth_train_CM.csv` (ba72cd1).
- **24 Dec:** pushed the World Bank RTFP dataset (3bb9c0c).
- **25 Dec:** created and pushed these project notes (84c8167).
- **25 Dec:** ran `build_price_features.py` and pushed it with `price_features_CM.csv`.

## Next steps / open questions

- [x] Build model features from prices (lagged, as of each forecast_date)
- [ ] Reproduce the persistence and climatology baselines for Cameroon
- [ ] Train a model on data up to 31 Dec 2024 only
