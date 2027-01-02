"""
Step 7: our first model, a multinomial logistic regression, tested on past rounds
against persistence.

What the model does
It reads one row of training_rows_CM.csv (one forecast: an area, a target month and a
lead time, with what was known on the forecast date) and gives a probability for each
phase. Multinomial logistic regression is the standard model for "which of several
categories": it gives every input one weight per phase, adds them up into a score per
phase, and turns the scores into probabilities that sum to 1. Training picks the weights
that make the phases that really happened as likely as possible.

How it is tested (a backtest, like baselines.py)
For each round from Feb 2021 to Oct 2024, and each lead, the model is trained only on the
rounds whose phase was published before the forecast date, then forecasts that round.
The forecasts are scored the way the benchmark scores them (RPS, log score, Brier score
for Phase 3+; lower is better) and compared with persistence on the same rows:
skill = 1 - model score / persistence score, so above 0 means the model is better.
  2023-24 rounds   the headline, all 4 scenarios together (persistence: RPS 0.0558)
  2021-22 rounds   a check on years with many more phase changes. The 2021 models have
                   only a few rounds to learn from.

Model inputs (model_inputs below), all as of the forecast date
  - the newest phase (yes/no for Phase 1, 2 and 3) and, per phase, its age in years, so
    the model can trust an old phase less than a fresh one
  - the newest phase for the target's month of the year, and its age, the same way
  - the share of the area's rounds in Phase 2 and in Phase 3+
  - the season of the target month and the region (yes/no inputs)
  - with prices: basket_change_3m, basket_change_12m and rice_change_12m, either as they
    are or relative to the national change (their _vs_national columns)
  - with ML2: FEWS NET's ML2 phase for the target month
Left out: hist_rounds (it mostly says how late the row is: at most 12 in training but 18
in the test rows), lead_months (the inputs above already say how fresh the information
is) and the _from_national flags.

Empty values
same_month_phase is empty when no round in the target's month of the year is visible yet
(4,128 early training rows). ml2_phase is empty when no ML2 projection for the target
month was visible (all of scenario 1 and every lead 4). For each, the model gets an extra
yes/no input "unknown", with the phase inputs all at 0, so it learns separate weights for
"no value". An empty value anywhere else stops the script with an error.

Values outside the training range
A linear model extrapolates without limit, so every number is capped at the smallest and
largest value in the rows the model was trained on. This matters for the 2026 rice drop
in Southwest (down to -0.74) and North (-0.35), when training never goes below -0.15. In
Southwest and Northwest the market survey changed in February 2026, so prices before and
after can't really be compared there (Task 2b, the teammates' task). Phases above 3 would
count as 3: Cameroon's training rows have none.

Four variants, to see what each data source adds:
  history                          FEWS NET phases, season and region only
  history + ML2                    plus FEWS NET's ML2 projection. We use it, so model.yaml
                                   must say uses_fewsnet_projections: yes (Asim reports such
                                   models separately from fully independent ones)
  history + ML2 + prices           plus the three price changes as they are
  history + ML2 + relative prices  plus the price changes minus the national change, which
                                   leaves out countrywide swings (see build_price_features.py)

Phases 4 and 5 never occurred in Cameroon's training rows, so the model can't predict
them. Every phase gets the benchmark's floor of 0.001, and the model shares out the
other 0.995, so phases 4 and 5 get exactly 0.001.

Output: outputs/model_scores_CM.csv, the scores by period and breakdown, like baseline_scores_CM.csv
Run:    py scripts/logistic_model.py   (after scripts/build_training_rows.py; takes about 20 seconds)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines import FLOOR, METRICS, P_COLS, around, score_rows

ROOT = Path(__file__).resolve().parent.parent  # the repo root (this script is in scripts/)
OUTPUTS = ROOT / "outputs"  # the CSVs our scripts write
LEADS = [1, 2, 3, 4]
FIRST_ROUND = pd.Period("2021-02", "M")  # earlier rounds are only training data
PERIODS = {"2023-24": [2023, 2024], "2021-22": [2021, 2022]}
PRICES = ["basket_change_3m", "basket_change_12m", "rice_change_12m"]
RELATIVE_PRICES = [c + "_vs_national" for c in PRICES]
VARIANTS = {"history": ([], False),   # name: (price inputs, use ML2)
            "history + ML2": ([], True),
            "history + ML2 + prices": (PRICES, True),
            "history + ML2 + relative prices": (RELATIVE_PRICES, True)}
METHODS = ["persistence", "climatology"] + list(VARIANTS)
NUMBERS = (["last_age", "same_month_age", "hist_share_phase2", "hist_share_phase3plus"]
           + PRICES + RELATIVE_PRICES)
PHASE_COLS = ["last_phase", "same_month_phase", "ml2_phase"]
CAN_BE_EMPTY = ["same_month_phase", "same_month_age", "ml2_phase"]
TOP_PHASE = 3  # the worst phase in Cameroon's training rows
ALPHA = 1.0    # regularisation strength (scikit-learn's default): larger alpha, smaller weights
TEST_LIKE = {1: "1 (Oct 2025)", 2: "2 (Feb 2026)", 3: "3 (Jun 2026)", 4: "4 (Oct 2026)"}


def model_inputs(rows, ranges, prices, ml2):
    """The numbers the model reads for each row (see "Model inputs" at the top).
    ranges holds the smallest and largest value of each number in the training rows,
    prices the price columns to use (none, PRICES or RELATIVE_PRICES)."""
    prices = list(prices)
    used = ["last_phase", "last_age", "same_month_phase", "same_month_age",
            "hist_share_phase2", "hist_share_phase3plus", "target_season", "region"]
    used += prices + (["ml2_phase"] if ml2 else [])
    empty = rows[used].isna().sum().drop(CAN_BE_EMPTY, errors="ignore")
    if empty.any():
        raise ValueError(f"unexpected empty values: {empty[empty > 0].to_dict()}")

    r = rows[used].copy()
    nums = [c for c in NUMBERS if c in used]
    r[nums] = r[nums].clip(ranges.loc["min", nums], ranges.loc["max", nums], axis=1)
    for c in PHASE_COLS:
        if c in used:
            r[c] = r[c].astype(float).clip(upper=TOP_PHASE)  # empty stays empty

    X = pd.DataFrame(index=rows.index)
    for k in range(1, TOP_PHASE + 1):
        X[f"last_phase_{k}"] = (r["last_phase"] == k).astype(float)
        X[f"last_phase_{k}_x_age"] = X[f"last_phase_{k}"] * r["last_age"] / 12
    X["same_month_unknown"] = r["same_month_phase"].isna().astype(float)
    for k in range(1, TOP_PHASE + 1):
        X[f"same_month_{k}"] = (r["same_month_phase"] == k).astype(float)
        X[f"same_month_{k}_x_age"] = X[f"same_month_{k}"] * (r["same_month_age"] / 12).fillna(0)
    X["share_phase2"] = r["hist_share_phase2"]
    X["share_phase3plus"] = r["hist_share_phase3plus"]
    X = X.join(pd.get_dummies(r["target_season"], prefix="season", dtype=float))
    X = X.join(pd.get_dummies(r["region"], prefix="region", dtype=float))
    if prices:
        X[prices] = r[prices]
    if ml2:
        X["ml2_unknown"] = r["ml2_phase"].isna().astype(float)
        for k in range(1, TOP_PHASE + 1):
            X[f"ml2_{k}"] = (r["ml2_phase"] == k).astype(float)
    return X


class PhaseModel:
    """Multinomial logistic regression on model_inputs. predict() gives p1..p5 per row."""

    def __init__(self, prices, ml2):
        self.prices, self.ml2 = prices, ml2

    def fit(self, rows):
        self.ranges = rows[NUMBERS].agg(["min", "max"])
        X = model_inputs(rows, self.ranges, self.prices, self.ml2)
        self.columns = X.columns
        # StandardScaler puts every input on the same scale (average 0, spread 1), so the
        # regularisation treats them alike. With 3 or more phases, LogisticRegression is
        # multinomial: one weight per input and phase, probabilities via the softmax.
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(alpha=ALPHA, max_iter=5000))
        self.pipe.fit(X, rows["observed"].astype(int))
        return self

    def predict(self, rows):
        X = model_inputs(rows, self.ranges, self.prices, self.ml2)
        X = X.reindex(columns=self.columns, fill_value=0.0)  # e.g. a region it never saw
        p = np.zeros((len(rows), len(P_COLS)))
        p[:, self.pipe.classes_ - 1] = self.pipe.predict_proba(X)
        # every phase gets the floor (0.001) and the model shares out the other 0.995, so
        # no probability is below the floor and the benchmark's flooring changes nothing
        p = FLOOR + (1 - FLOOR * len(P_COLS)) * p
        return pd.DataFrame(p, index=rows.index, columns=P_COLS)


def references(rows):
    """Persistence (the bar) and climatology (each phase's share of the area's rounds
    seen so far) for the same rows."""
    clim = pd.DataFrame(0.0, index=rows.index, columns=P_COLS)
    clim["p2"] = rows["hist_share_phase2"]
    clim["p3"] = rows["hist_share_phase3plus"]
    clim["p1"] = 1 - clim["p2"] - clim["p3"]
    return [around(rows["last_phase"]).assign(method="persistence"),
            clim.assign(method="climatology")]


def backtest(rows, variants=VARIANTS):
    """Replay every round from FIRST_ROUND on. For each round and lead, train on the
    rounds published before the forecast date, then forecast. Returns p1..p5 and the
    method for every forecast (index = the row's index in rows)."""
    month = pd.PeriodIndex(rows["target_month"], freq="M")
    parts = references(rows[month >= FIRST_ROUND])
    fitted = {}  # models by the newest round they learned from; leads 1-3 share one
    for t in sorted(set(month[month >= FIRST_ROUND])):
        for lead in LEADS:
            # a round's phase is published in its own month and forecast dates are the
            # 1st of a month, so "before the forecast date" means an earlier month
            known = month < t - lead
            newest = month[known].max()
            if newest not in fitted:
                fitted[newest] = {name: PhaseModel(*use).fit(rows[known])
                                  for name, use in variants.items()}
            target = rows[(month == t) & (rows["lead_months"] == lead)]
            for name, model in fitted[newest].items():
                parts.append(model.predict(target).assign(method=name))
    return pd.concat(parts)


def score(preds, rows):
    """The benchmark's scores for every forecast, with the details used for breakdowns."""
    info = rows.loc[preds.index, ["target_month", "lead_months", "scenario", "observed",
                                  "last_phase"]].reset_index(drop=True)
    out = pd.concat([info, score_rows(preds[P_COLS].to_numpy(), info["observed"])], axis=1)
    out["method"] = preds["method"].to_numpy()
    out["year"] = out["target_month"].str[:4].astype(int)
    # changed: the phase differs from the newest phase the forecast could see
    out["change"] = np.where(out["observed"] != out["last_phase"], "changed", "same")
    out["all"] = "all"
    return out


def summarise(scores, by):
    """Mean scores per group and method, with skill vs persistence on the same rows."""
    g = scores.groupby([by, "method"], sort=False)
    out = g[METRICS].mean()
    out["n"] = g.size()
    pers = out.xs("persistence", level="method")
    for m in METRICS:
        out["skill_" + m] = 1 - out[m] / pers[m].reindex(out.index.get_level_values(by)).to_numpy()
    return out.reset_index().rename(columns={by: "group"})


def show(table, period, breakdown, value="rps", names=None):
    """One breakdown as a table: methods down, groups across."""
    t = table[(table["period"] == period) & (table["breakdown"] == breakdown)]
    t = t.pivot(index="method", columns="group", values=value).reindex(METHODS)
    t.columns = [names.get(c, c) if names else c for c in t.columns]
    t.index.name = None
    fmt = "{:+.3f}" if value.startswith("skill") else "{:.4f}"
    return t.map(fmt.format).to_string()


def overall(table, period):
    """Every score and its skill vs persistence, for one period."""
    t = table[(table["period"] == period) & (table["breakdown"] == "overall")]
    t = t.set_index("method").reindex(METHODS)
    cols = {}
    for m, label in [("rps", "RPS"), ("log", "log"), ("brier3", "Brier 3+")]:
        cols[label] = t[m].map("{:.4f}".format)
        cols[label + " skill"] = t["skill_" + m].map("{:+.3f}".format)
    out = pd.DataFrame(cols)
    out.index.name = None
    return out.to_string()


def main():
    parser = argparse.ArgumentParser(description="Backtest the logistic regression model against persistence.")
    parser.add_argument("--rows", default=OUTPUTS / "training_rows_CM.csv")
    parser.add_argument("--out", default=OUTPUTS / "model_scores_CM.csv")
    args = parser.parse_args()

    rows = pd.read_csv(args.rows)
    empty = rows[CAN_BE_EMPTY].isna().sum()
    print(f"{len(rows)} training rows. Empty values, given the model as 'unknown' inputs: "
          f"same_month_phase {empty['same_month_phase']}, ml2_phase {empty['ml2_phase']}")

    scores = score(backtest(rows), rows)
    tables = []
    for period, years in PERIODS.items():
        s = scores[scores["year"].isin(years)]
        for breakdown, by in [("overall", "all"), ("scenario", "scenario"), ("lead", "lead_months"),
                              ("change", "change"), ("year", "year"), ("round", "target_month")]:
            tables.append(summarise(s, by).assign(period=period, breakdown=breakdown))
    table = pd.concat(tables, ignore_index=True)
    if table.groupby(["period", "breakdown", "group"])["n"].nunique().gt(1).any():
        raise RuntimeError("the methods were scored on different rows")
    table = table[["period", "breakdown", "group", "method", "n"] + METRICS
                  + ["skill_" + m for m in METRICS]]
    table.to_csv(args.out, index=False, float_format="%.4f")

    head = "2023-24"
    n = table.query("period == @head and breakdown == 'overall'")["n"].iloc[0]
    print(f"\n{head} rounds, all 4 scenarios ({n} forecasts). Lower scores are better; "
          "skill above 0 beats persistence.")
    print(overall(table, head))
    print("\nRPS by scenario (the test target it imitates):")
    print(show(table, head, "scenario", names=TEST_LIKE))
    print("\nRPS by lead (months ahead):")
    print(show(table, head, "lead"))
    counts = table.query("period == @head and breakdown == 'change' and method == 'persistence'")
    counts = dict(zip(counts["group"], counts["n"]))
    print(f"\nRPS where the phase changed ({counts['changed']} forecasts) "
          f"or stayed the same ({counts['same']}):")
    print(show(table, head, "change"))

    check = "2021-22"
    n = table.query("period == @check and breakdown == 'overall'")["n"].iloc[0]
    print(f"\n{check} rounds, the check ({n} forecasts):")
    print(overall(table, check))
    print("\nRPS skill vs persistence by year:")
    by_year = pd.concat([table[table["period"] == p] for p in PERIODS])
    by_year = by_year[by_year["breakdown"] == "year"].pivot(index="method", columns="group",
                                                            values="skill_rps")
    by_year = by_year.reindex(METHODS).drop(index="persistence")
    by_year.index.name = None
    by_year.columns.name = None
    print(by_year.map("{:+.3f}".format).to_string())
    print(f"\nWrote {Path(args.out).name} ({len(table)} rows)")


if __name__ == "__main__":
    main()
