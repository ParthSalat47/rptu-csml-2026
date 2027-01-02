# Project notes: Cameroon famine forecasting (CSML 2026)

Last updated: 2 Jan 2027

## Goal

For each Cameroon area and target month in `tasks_CM.csv`, predict the **IPC phase (1–5)** that FEWS NET will record as the current situation, as **probabilities p1–p5**.

- Target months: Oct 2025, Feb 2026, Jun 2026, Oct 2026
- Lead times: 1–4 months ahead of each target

First milestone: initial results and a working prototype for Prof. Flaxman. We improve the forecasts afterwards, based on his feedback, so the first model doesn't need to be impressive.

The full rules are in Asim's repo: `D:\Masters\RPTU\Studies\Sem 3\Project\Asim\rptu-csml-2026\Asim\README.md`. Check there first.

## Key rules

- **Training cutoff: 31 Dec 2024.** Everything used to fit, tune or select the model (labels and inputs) must be about periods up to this date.
- **Input cutoff: each task's `forecast_date`.** Example: for forecast_date 2025-07-01, inputs may only cover periods up to 30 Jun 2025.
- Use data as it was at the time. If a series was revised or imputed later (e.g. RTFP prices), say so under `notes` in `model.yaml`.
- `truth_train` ends in Oct 2024. FEWS NET published nothing between Oct 2024 and Oct 2025.

## What to submit

- `forecasts.csv`: exactly 8 columns, `forecast_date, fnid, target_month, p1..p5`. One row per task, and each row sums to 1. Never use a probability of exactly 0 (scores are floored at 0.001).
- `model.yaml`: team, data_sources, method, uses_fewsnet_projections, notes. Ours is written by hand, so update it whenever the model or its data changes.
- Each group submits one model: both files go in `submissions/<team>/`. Ours is `submissions/3B-prices/`, following Group 3A's `3A-climate`.
- Check the file with `py ASIM_DATA/validate_submission.py submissions/3B-prices/forecasts.csv ASIM_DATA/tasks_CM.csv`. `make_forecasts.py` runs this check itself.

## Scoring

- Main metric: **ranked probability score (RPS)**. Also log score and Brier score for Phase 3+. Lower is better for all three.
- Baselines: Persistence (0.8 on the last phase, 0.1 on each neighbour), Climatology, FEWS NET ML2 projections.
- Skill vs persistence = 1 − (our score ÷ persistence score). Above 0 means we beat persistence.

## Data in this repo

| File | What it is |
| --- | --- |
| `ASIM_DATA/tasks_CM.csv` | 1,536 Cameroon forecast tasks |
| `ASIM_DATA/truth_train_CM.csv` | 1,440 FEWS NET training labels (from 2020) |
| `ASIM_DATA/fewsnet_cs_recent_CM.csv` | 288 FEWS NET phases for Oct 2025, Feb 2026 and Jun 2026 (Task 1, the teammates' task). These are test answers: use them only as inputs of later forecasts, never to train, tune or check a model |
| `ASIM_DATA/fewsnet_projections_CM.csv` | FEWS NET's ML1/ML2 projections for Cameroon (13,440 rows, copied from Asim's file) |
| `ASIM_DATA/areas_CM.csv` | The 96 Cameroon areas with their region (ADMIN1), copied from Asim's file |
| `WorldBankDataset - CMR_RTFP_mkt_2007_2026-12-14.csv` | World Bank real-time food prices by market, 2007–2026 (27 MB) |
| `ASIM_DATA/Forecast Submission Standard.pdf` | Partial copy of the rules (no cutoffs) |
| `ASIM_DATA/Data_Cleaning_Exploration_and_Country_Selection.ipynb` | Asim's data cleaning and country selection |
| `ASIM_DATA/validate_submission.py` | Asim's checker for `forecasts.csv`, copied from Asim's repo on 27 Dec |
| `Cameroon_context.ipynb`, `EDA.ipynb`, `EDA_COUNTRY_LEVEL.ipynb` | Our EDA notebooks |
| `task2b_rice_price_analysis_CM.ipynb` | Is the 2026 rice drop real? (Task 2b, the teammates' task) |

- Our scripts are in `scripts/`, and the CSVs they write are in `outputs/`. The exception is `forecasts.csv`, which goes to `submissions/3B-prices/`. Run them from the repo root, in this order: `py scripts/build_price_features.py`, `baselines.py`, `build_training_rows.py`, `logistic_model.py`, `make_forecasts.py`. The scripts below are named without the folder. `fetch_recent_fewsnet_cs.py` (Task 1, the teammates' task) made `fewsnet_cs_recent_CM.csv` and doesn't need to run again.
- The scripts need pandas, numpy and scikit-learn (`py -m pip install pandas numpy scikit-learn`). Our results were made with Python 3.14.2, pandas 3.1.2, numpy 2.5.5 and scikit-learn 1.10.0. Nothing in them is random, so there are no seeds to fix and a rerun gives the same files.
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

Columns:

- `region`, `data_month` (last month of prices used), `forecast_date` (the forecast date that row is for)
- `n_markets` (how many of the region's markets had a price that month)
- `basket_change_3m`, `basket_change_12m`, `rice_change_12m`: log changes, where 0.10 ≈ +10%
- a `_from_national` column for each feature: True when the region had no prices of its own and the national figure was used
- a `_vs_national` column for each feature: the region's change minus the national change (item by item, then averaged), 0 when the region has no prices of its own. Countrywide swings, like the 2022 food price spike, hit every region at once, so a model can mistake them for whatever else happened that year; the relative change keeps only what is special about the region

## Baselines (baselines.py → baseline_scores_CM.csv)

The 2025–26 truth isn't shared, so the script pretends to forecast every round from Feb 2021 to Oct 2024, at leads 1–4. Each forecast uses only FEWS NET data published before its forecast date. The headline uses the 2023–24 rounds (2,304 tasks), where we'll also compare our models.

| Baseline (2023–24) | RPS | Skill vs persistence |
| --- | --- | --- |
| Persistence | 0.053 | 0 |
| Climatology | 0.051 | +0.04 |
| FEWS NET ML2 (leads 1–3 only) | 0.057 | −0.11 |
| Stale persistence: the phase from 12 months earlier (our own check) | 0.052 | +0.01 |

What we learned:

- 2023–24 was calm. Only 5% of tasks changed phase, against 21% in 2021 and 16% in 2022. In calm years persistence is very hard to beat. In 2021–22, climatology and last year's phase beat it by about 40%.
- Changes are seasonal. A few Phase 3 areas drop to Phase 2 in October and go back up in February, so last year's phase for the same month often beats the latest phase.
- Leads 1–3 get exactly the same FEWS NET information (the same latest round and the same ML2), so every baseline gives the same forecast at all three. Only data that updates monthly, like prices, can make a 1-month forecast better than a 3-month one.
- FEWS NET ML2 catches most changes but predicts June worsenings that don't happen.
- For the Oct 2025 target the newest phase is Oct 2024, so the benchmark's persistence there is our stale persistence. It is about as strong as fresh persistence.
- 2023–24 has only 108 changed tasks, so comparing models on those two years alone is noisy. Check 2021–22 as well.
- Open question for Asim: persistence on Phase 1 or 5 has only one neighbour. We rescale to 0.89/0.11. If Asim uses 0.9/0.1, persistence's RPS goes from 0.0528 to 0.0513.

## Training rows (build_training_rows.py → training_rows_CM.csv, test_rows_CM.csv)

One row per forecast (area, target month, lead), with everything a model may know on its forecast date. The script's docstring has the details.

- `training_rows_CM.csv`: 20,256 rows for the Jun 2020 – Oct 2024 rounds, with the phase FEWS NET recorded (`observed`). `test_rows_CM.csv`: the 1,536 tasks, with the same columns.
- The 2025 gap: FEWS NET published nothing from Nov 2024 to Sep 2025. So each training forecast is built 4 times (`scenario` 1–4), each hiding the same months the gap hides for one test target (Oct 2025, Feb 2026, Jun 2026, Oct 2026). Validate on all 4 scenarios together.
- Features: the newest phase and its age, the newest phase for the same month of the year, the area's history (number of rounds, share in Phase 2 and 3+), FEWS NET's ML2 projection (declare it in `model.yaml` if used), season, lead, region and the price features.
- Bar to beat: persistence on the 2023–24 rows over all 4 scenarios has RPS 0.0558. That's above the 0.053 under Baselines because in scenario 2 the 4-month forecasts only know a phase from 16 months before the target.
- Empty values: `same_month_*` in 4,128 early training rows, and `ml2_phase` wherever FEWS NET published no projection. `logistic_model.py` gives both to the model as "unknown" inputs.
- The test rows also know the FEWS NET phases of Oct 2025, Feb 2026 and Jun 2026 (Task 1, the teammates' task), each only for forecasts dated from the next month on. With them, the newest phase is as old as in the matching training scenario.

## First model (logistic_model.py → model_scores_CM.csv)

A multinomial logistic regression on the training rows, backtested like the baselines: each round from Feb 2021 on is forecast by a model trained only on rounds published before the forecast date. Empty values become "unknown" inputs, and numbers are capped at the training range (e.g. the 2026 rice drop). The script's docstring has the details.

| Model (all 4 scenarios) | RPS 2023–24 | Skill | RPS 2021–22 | Skill |
| --- | --- | --- | --- | --- |
| Persistence | 0.0558 | 0 | 0.1441 | 0 |
| History (FEWS NET phases, season, region) | 0.0434 | +0.22 | 0.0666 | +0.54 |
| History + ML2 | 0.0399 | +0.29 | 0.0678 | +0.53 |
| History + ML2 + prices | 0.0504 | +0.10 | 0.0706 | +0.51 |
| History + ML2 + relative prices (`_vs_national`) | 0.0506 | +0.09 | 0.0654 | +0.55 |

What we learned:

- The model beats persistence in both periods, mostly on the forecasts where the phase changed (2023–24 RPS 0.25, against 0.81 for persistence).
- Raw prices make it worse in both periods, at every regularisation strength tried, and the basket weight has a backwards sign (bigger price rises → less Phase 3): the model fits countrywide swings that happened to coincide with other changes.
- Relative prices fix 2021–22: there they give the best model on all three scores. In 2023–24 they still hurt, 94% of it in Southwest. There, 10, 11 and 5 of the 11 areas dropped to Phase 2 in October 2020, 2021 and 2022, but all 11 stayed in Phase 3 throughout 2023–24; the price model put even more probability on Phase 2 there than the model without prices (0.29 vs 0.24 in 2023, 0.17 vs 0.06 in 2024).
- Tried in a prototype, no better: using prices only for areas that were ever in Phase 2 or worse.
- ML2 helps in 2023–24 but not in 2021–22. We use it (see Next steps).
- Scenario 1 (like Oct 2025, newest phase a year old): the model loses to persistence in 2023–24 (0.0567 vs 0.0522) and wins in 2021–22 (0.0780 vs 0.0920).

## Forecasts (make_forecasts.py → submissions/3B-prices/forecasts.csv)

The prototype model, history + ML2 + relative prices, trained once on all 20,256 training rows (the Jun 2020 – Oct 2024 rounds) and run on the 1,536 test rows. The script checks the file itself and with Asim's validator, which says it is valid.

- The test rows include Task 1's phases (the teammates' task) since 2 Jan, so the forecasts are no longer provisional. The 480 forecasts dated up to 1 Oct 2025 stayed the same, and 907 of the other 1,056 changed.
- 41 of the 1,536 forecasts predict a change from the newest known phase:

| Target | Areas | Forecast change | Lead times |
| --- | --- | --- | --- |
| Feb 2026 | 3 in Far North | Phase 2 → 3 | 1–4 months |
| Feb 2026 | 2 in Littoral, 1 in East | Phase 1 → 2 | 1–3 months |
| Jun 2026 | the same 6 areas | the same changes | 4 months only |
| Oct 2026 | the same 3 in Far North | Phase 3 → 2 | 1–4 months |
| Oct 2026 | the same 2 in Littoral | Phase 2 → 1 | 4 months only |

- The model is very sure about the areas in Phase 3: in Northwest and Southwest, p3 is 0.85–0.95 for Oct 2025 and Oct 2026, and 0.996 (the highest it can give) for Feb and Jun 2026.
- Capped at the training range: the relative 12-month rice change in 77 rows and the relative 3-month basket change in 22.

## The 2026 rice drop (Task 2b, the teammates' task)

Rasika's notebook is `task2b_rice_price_analysis_CM.ipynb`. We checked it against WFP's own price data ([on HDX](https://data.humdata.org/dataset/wfp-food-prices-for-cameroon), up to Sep 2026).

- **Southwest: we can't trust the fall.** Rice cost about 600–700 XAF/kg in 2023, mostly 900–1,200 in late 2024 and 2025, and 500–650 in Feb 2026, close to the other markets. But the price survey changed in the same month: WFP now records only 6–8 products in Buea, Kumba and Mamfé, against 28 before. Beef stopped and maize started. The two surveys don't overlap, so nobody can tell how much of the fall is real.
- **Northwest has the same problem, and it isn't only rice.** The survey also changed in Bamenda, Kumbo and Nkambe (7–9 products, against 20–25 before). And in Southwest, palm oil fell by 21–27% too, so the basket is affected as well.
- **North looks fine.** Almost the same products are recorded before and after, so the smaller fall there (Garoua −23%) is probably real.
- **The effect on our forecasts is small.** We tested comparing prices only within the same survey. 66 forecasts move by more than 1 percentage point, at most by 8.5, all for Oct 2026 in Southwest and Northwest. The most likely phase never changes. So the prototype stays as it is, and `model.yaml` mentions the survey change.
- **Possible fix:** never compare prices across Feb 2026 in these six markets. The idea comes from 2026 data, and rule 1 says nothing from 2025 or 2026 may influence the model, so ask Asim first.
- **To correct in the notebook:** the final conclusion explains the fall with real causes (Indian imports, subsidies, less conflict), against its own Checks 1–4. Check 5 expects two different WFP rice products, but WFP has the same one before and after (imported long-grain rice, retail, per kg). WFP's HDX data also doesn't end in early 2024.

## Progress log

- **Before 23 Dec:** initial EDA and data cleaning for Cameroon (commit 953a0d4).
- **23 Dec:** pushed `tasks_CM.csv` and `truth_train_CM.csv` (ba72cd1).
- **24 Dec:** pushed the World Bank RTFP dataset (3bb9c0c).
- **24 Dec:** made a page of parallel tasks for teammates, [Cameroon forecast team tasks](https://claude.ai/artifact/R3nCGGRwhHuiHpN2Amc7wf). Task 1: FEWS NET phases for Oct 2025, Feb 2026 and Jun 2026. Task 2a: do prices move before phases change? Task 2b: is the 2026 rice drop in Southwest and North real?
- **25 Dec:** ran `build_price_features.py` and pushed it with `price_features_CM.csv`.
- **25 Dec:** Asim answered all our open questions except the 2026 rice drop (Task 2b).
- **25 Dec:** added `baselines.py`: persistence, climatology and FEWS NET ML2 backtested on the 2021–2024 rounds (results under Baselines).
- **26 Dec:** added `build_training_rows.py`: training rows (2020–2024, with the 2025 gap simulated) and test rows for the model.
- **26 Dec:** added `logistic_model.py`, the first model: it beats persistence in the backtest, and prices don't help it yet (results under First model).
- **26 Dec:** added price changes relative to the national change (`_vs_national`): they give the best model in 2021–22 but still hurt in 2023–24 (results under First model).
- **27 Dec:** chose history + ML2 + relative prices for the prototype and added `make_forecasts.py`: our first `forecasts.csv`, valid by Asim's checker, provisional until Task 1's data (the teammates' task) arrives (see Forecasts).
- **28 Dec:** moved our scripts to `scripts/` and the CSVs they write to `outputs/`.
- **2 Jan:** merged Task 1 and Task 2b (the teammates' tasks), rebuilt the forecasts with FEWS NET's newest phases and wrote `model.yaml`. The prototype submission is complete.

## Next steps / open questions

- [x] Build model features from prices (lagged, as of each forecast_date)
- [x] Reproduce the persistence and climatology baselines for Cameroon (`baselines.py`)
- [ ] Asim: how does persistence handle Phase 1 and 5? (see Baselines; asked in issue #2 on 25 Dec, no answer yet)
- [ ] Asim: may we stop comparing prices across Feb 2026 in the six markets with a new survey, or does rule 1 forbid it? (see The 2026 rice drop)
- [ ] Asim: tell them that we cover only Cameroon, and ask for the deadline (Group 3A asked in issue #4 on 9 Dec, no answer yet)
- [ ] Hand in `submissions/3B-prices/`. Team 6 did it on 28 Dec with a pull request to the course repository (#15) that adds only its two files. A pull request from our `main` would add all our files, so use a separate branch
- [ ] Before handing in: compare Aditya's models (LightGBM, XGBoost and Extra Trees, branch `aditya-famine-detection`) with ours on the same backtest. Each group submits one model, and Aditya's are scored with accuracy and F1 so far, not RPS
- [x] Build training rows (`build_training_rows.py`)
- [x] Rebuild the test rows with `fewsnet_cs_recent_CM.csv` from Task 1 (the teammates' task), then rerun `make_forecasts.py`
- [x] Train a first model on data up to 31 Dec 2024 only (`logistic_model.py`)
- [x] Price changes relative to the national change (`_vs_national`)
- [x] Choose the model for the prototype: history + ML2 + relative prices (decided 27 Dec: best in 2021–22, and uses our price data; history + ML2 was best in 2023–24)
- [ ] After the Prof's feedback: more ways to make prices useful, guided by Task 2a (the teammates' task), e.g. a stronger penalty on the price weights only
- [ ] Before adding beef, oil, fish (mackerel) or wheat flour as a feature of its own: check whether it has gaps like maize did. In many months of 2018–2022 no market had maize prices 12 months apart, so a maize column would be empty for about 40% of training rows. All four already count in the basket
- [x] Use FEWS NET's ML2 projections as a model input (decided 26 Dec; Asim reports such models separately)
- [ ] Try stronger regularisation: alpha 10 was slightly better for the history model in both periods
- [ ] Try ordinal regression. Multinomial logistic regression treats the phases as unrelated categories; ordinal regression knows they are ordered (2 lies between 1 and 3), and RPS rewards forecasts that land close to the real phase
- [x] Forecast the test rows: `make_forecasts.py` → `submissions/3B-prices/forecasts.csv`
- [x] Write `model.yaml` in `submissions/3B-prices/` (step 10), with `uses_fewsnet_projections: yes`
- [x] Task 1 (teammate): recent FEWS NET phases → `fewsnet_cs_recent_CM.csv`
- [ ] Task 2a (teammate): notebook on whether price changes come before phase changes
- [x] Task 2b (teammate): is the 2026 rice drop real? (see The 2026 rice drop)
- [ ] Task 2b (teammate): correct the notebook's conclusion and Check 5 (see The 2026 rice drop)
