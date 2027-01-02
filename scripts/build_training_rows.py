"""
Step 5: the table our model learns from, one row per forecast.

Each row is one forecast: an area (fnid), a target month and a lead time (1-4 months),
made on forecast_date = the target month minus the lead. The columns hold everything a
model may know on that forecast date, built only from data published before it. The
training rows also hold the phase FEWS NET recorded (observed), which the model learns
to predict. Both files go to the outputs folder:

  training_rows_CM.csv  past rounds, Jun 2020 to Oct 2024, with observed. Fit, tune and
                        compare models on these only (training cutoff: 31 Dec 2024).
  test_rows_CM.csv      the 1,536 tasks of tasks_CM.csv, with the same columns but no
                        observed. A trained model's forecasts for them are our submission.

The 2025 gap
FEWS NET published nothing for Cameroon from November 2024 to September 2025. So our
October 2025 forecasts only know October 2024, and no test forecast sees a February or
June 2025 round. A model trained on normal years would never have seen such a gap. So
every training forecast is built four times, as scenarios 1-4. Each scenario hides the
same 11 months of FEWS NET publications that the gap hides for one test target
(T is the target month):

  scenario  like test target  hides publications from  so the newest phase is from
  1         Oct 2025          T-11 to T-1              T-12 (a year old)
  2         Feb 2026          T-15 to T-5              T-4 (T-16 at lead 4)
  3         Jun 2026          T-19 to T-9              T-4 (T-8 at lead 4)
  4         Oct 2026          T-23 to T-13             T-4 (T-8 at lead 4)

For the test rows the same rule hides nothing, because those months really are empty.
Validate models on all four scenarios: together they look like the test.

Features (all as of the forecast date)
  last_phase, last_age       the newest published phase, and how many months before
                             the target month it was
  same_month_phase, same_month_age   the same for the newest round in the target's month
                             of the year (Feb, Jun or Oct), because phases are seasonal
  hist_rounds, hist_share_phase2, hist_share_phase3plus   how many of the area's rounds
                             are published, and the share of them in Phase 2 and in 3+
  ml2_phase                  FEWS NET's own ML2 projection for the target month, where
                             one was published. A model that uses it must say
                             uses_fewsnet_projections: yes in model.yaml.
  target_season, lead_months, region
  basket_change_3m, basket_change_12m, rice_change_12m and their _from_national flags:
                             the region's food price changes up to the month before
                             the forecast date, from price_features_CM.csv; the
                             _vs_national columns are the same changes minus the
                             national change

Test rows also use the FEWS NET phases published after October 2024 (Oct 2025, Feb 2026
and Jun 2026), from ASIM_DATA/fewsnet_cs_recent_CM.csv, which our teammates made in Task 1.
Rule 2 allows this for inputs; training never uses them. Without that file, the 2026 test
rows would only know October 2024, and the script says so.

Run:  py scripts/build_training_rows.py   (after scripts/build_price_features.py)
"""

import argparse
from pathlib import Path

import pandas as pd

from baselines import load_ml2, load_truth

ROOT = Path(__file__).resolve().parent.parent  # the repo root (this script is in scripts/)
OUTPUTS = ROOT / "outputs"  # the CSVs our scripts write
LEADS = [1, 2, 3, 4]
SCENARIOS = [1, 2, 3, 4]
TEST_SCENARIO = {"2025-10": 1, "2026-02": 2, "2026-06": 3, "2026-10": 4}
FIRST_TARGET = pd.Period("2020-06", "M")  # the first round that has a round before it
SEASON = {2: "Feb", 6: "Jun", 10: "Oct"}
PRICE_COLS = ["basket_change_3m", "basket_change_3m_from_national",
              "basket_change_12m", "basket_change_12m_from_national",
              "rice_change_12m", "rice_change_12m_from_national",
              "basket_change_3m_vs_national", "basket_change_12m_vs_national",
              "rice_change_12m_vs_national"]
ID_COLS = ["forecast_date", "fnid", "target_month", "lead_months", "scenario"]
FEATURES = ["region", "target_season", "last_phase", "last_age", "same_month_phase",
            "same_month_age", "hist_rounds", "hist_share_phase2", "hist_share_phase3plus",
            "ml2_phase"] + PRICE_COLS
WHOLE_NUMBERS = ["last_phase", "last_age", "same_month_phase", "same_month_age",
                 "hist_rounds", "ml2_phase", "observed"]


def month_number(s):
    """Months counted from year 0, for a Series of dates, monthly periods or 'YYYY-MM'
    text. As whole numbers, months like 'T-11 to T-1' become plain arithmetic."""
    if not (isinstance(s.dtype, pd.PeriodDtype) or pd.api.types.is_datetime64_any_dtype(s)):
        s = pd.to_datetime(s)
    return s.dt.year * 12 + s.dt.month - 1


def training_rows(truth):
    """Every area and round from FIRST_TARGET on, at each lead and scenario, with observed."""
    rounds = truth[truth["month"] >= FIRST_TARGET]
    parts = [pd.DataFrame({"forecast_date": (rounds["month"] - lead).dt.strftime("%Y-%m-01"),
                           "fnid": rounds["fnid"],
                           "target_month": rounds["month"].dt.strftime("%Y-%m"),
                           "lead_months": lead,
                           "scenario": scenario,
                           "observed": rounds["phase"]})
             for scenario in SCENARIOS for lead in LEADS]
    return pd.concat(parts, ignore_index=True)


def test_rows(tasks_path):
    """The tasks of tasks_CM.csv, each with the scenario its target month matches."""
    t = pd.read_csv(tasks_path, dtype=str)
    rows = pd.DataFrame({"forecast_date": t["forecast_date"],
                         "fnid": t["fnid"],
                         "target_month": t["target_month"],
                         "lead_months": t["lead_months"].astype(int),
                         "scenario": t["target_month"].map(TEST_SCENARIO)})
    if rows["scenario"].isna().any():
        raise ValueError("tasks_CM.csv has a target month that isn't in TEST_SCENARIO")
    return rows


def newest(pairs, by):
    """For each row, its pair with the largest value of `by` (the newest one)."""
    return pairs.sort_values(by).drop_duplicates("row", keep="last").set_index("row")


def add_features(rows, cs, ml2, areas, prices):
    """Add the feature columns to rows, using only what each row may see (see the top)."""
    rows = rows.reset_index(drop=True)
    t = month_number(rows["target_month"])
    key = pd.DataFrame({"row": rows.index, "fnid": rows["fnid"], "t": t,
                        "f": month_number(rows["forecast_date"]),
                        "hide_from": t - (4 * rows["scenario"] + 7),
                        "hide_to": t - (4 * rows["scenario"] - 3)})

    def visible(pairs):
        # Published before the forecast date: forecast dates are always the 1st of a
        # month, so that means published in an earlier month. And not hidden by the
        # row's scenario.
        hidden = (pairs["pub"] >= pairs["hide_from"]) & (pairs["pub"] <= pairs["hide_to"])
        return pairs[(pairs["pub"] < pairs["f"]) & ~hidden]

    # FEWS NET current-situation rounds: every (row, round) pair the row may see
    rounds = pd.DataFrame({"fnid": cs["fnid"], "m": month_number(cs["month"]),
                           "pub": month_number(cs["reporting_date"]), "phase": cs["phase"]})
    seen = visible(key.merge(rounds, on="fnid"))
    last = newest(seen, "m")
    same = newest(seen[seen["m"] % 12 == seen["t"] % 12], "m")

    feats = pd.DataFrame(index=rows.index)
    feats["last_phase"] = last["phase"]
    feats["last_age"] = t - last["m"]
    feats["same_month_phase"] = same["phase"]
    feats["same_month_age"] = t - same["m"]
    feats["hist_rounds"] = seen.groupby("row").size()
    feats["hist_rounds"] = feats["hist_rounds"].fillna(0)
    feats["hist_share_phase2"] = (seen["phase"] == 2).groupby(seen["row"]).mean()
    feats["hist_share_phase3plus"] = (seen["phase"] >= 3).groupby(seen["row"]).mean()

    # FEWS NET's ML2 projections: one copy of each projection for every month its window
    # covers, so it can be matched to the target month directly
    proj = pd.DataFrame({"fnid": ml2["fnid"], "pub": month_number(ml2["reporting_date"]),
                         "start": month_number(ml2["start"]), "end": month_number(ml2["end"]),
                         "phase": ml2["phase"]})
    longest = int((proj["end"] - proj["start"]).max())
    covers = pd.concat([proj.assign(t=proj["start"] + i) for i in range(longest + 1)])
    covers = covers[covers["t"] <= covers["end"]]
    seen_ml2 = visible(key.merge(covers[["fnid", "t", "pub", "phase"]], on=["fnid", "t"]))
    feats["ml2_phase"] = newest(seen_ml2, "pub")["phase"]

    out = pd.concat([rows, feats], axis=1)
    out["target_season"] = (t % 12 + 1).map(SEASON)
    out = out.merge(areas, on="fnid", how="left", validate="many_to_one")
    out = out.merge(prices, on=["region", "forecast_date"], how="left", validate="many_to_one")
    if out["region"].isna().any() or out[PRICE_COLS].isna().any().any():
        raise ValueError("some rows have no region or no price features")
    for c in WHOLE_NUMBERS:
        if c in out:
            out[c] = out[c].astype("Int64")
    return out[ID_COLS + FEATURES + (["observed"] if "observed" in out else [])]


def find_recent(given):
    """The teammates' Task 1 file of FEWS NET phases published after October 2024, if it is there."""
    if given:
        return Path(given)
    for p in (ROOT / "fewsnet_cs_recent_CM.csv", ROOT / "ASIM_DATA" / "fewsnet_cs_recent_CM.csv"):
        if p.exists():
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="Build the training and test rows for the Cameroon model.")
    parser.add_argument("--data", default=ROOT / "ASIM_DATA", help="folder with the *_CM.csv files")
    parser.add_argument("--prices", default=OUTPUTS / "price_features_CM.csv")
    parser.add_argument("--recent-cs", help="fewsnet_cs_recent_CM.csv from the teammates' Task 1 (found automatically)")
    parser.add_argument("--out-dir", default=OUTPUTS)
    args = parser.parse_args()
    data, out_dir = Path(args.data), Path(args.out_dir)

    truth = load_truth(data / "truth_train_CM.csv")
    ml2 = load_ml2(data / "fewsnet_projections_CM.csv")
    areas = (pd.read_csv(data / "areas_CM.csv", usecols=["fnid", "ADMIN1"])
               .rename(columns={"ADMIN1": "region"}))
    prices = pd.read_csv(args.prices, usecols=["region", "forecast_date"] + PRICE_COLS)

    # Training rows see truth_train only: nothing published after the training cutoff.
    train = add_features(training_rows(truth), truth, ml2, areas, prices)
    no_phase = train["last_phase"].isna()  # early rows whose scenario hides every round
    train = train[~no_phase].sort_values(["target_month", "fnid", "lead_months", "scenario"])

    recent = find_recent(args.recent_cs)
    cs_test = truth
    if recent is not None:
        cs_test = pd.concat([truth, load_truth(recent)], ignore_index=True)
        if cs_test.duplicated(["fnid", "month"]).any():
            raise ValueError(f"{recent.name} repeats rounds that are already in truth_train")
    test = add_features(test_rows(data / "tasks_CM.csv"), cs_test, ml2, areas, prices)

    train.to_csv(out_dir / "training_rows_CM.csv", index=False, float_format="%.4f")
    test.to_csv(out_dir / "test_rows_CM.csv", index=False, float_format="%.4f")

    print(f"training_rows_CM.csv: {len(train)} rows: {train['target_month'].nunique()} rounds "
          f"({train['target_month'].min()} to {train['target_month'].max()}) x 96 areas x 4 leads "
          f"x 4 scenarios, minus {int(no_phase.sum())} early rows with no phase to see yet")
    counts = train["observed"].value_counts().sort_index()
    print("  observed phases:", ", ".join(f"Phase {k}: {v}" for k, v in counts.items()))
    print(f"test_rows_CM.csv: {len(test)} rows")
    if recent is None:
        print("  No fewsnet_cs_recent_CM.csv yet (Task 1, the teammates' task), so the 2026 test rows only know Oct 2024.")
    else:
        print(f"  with FEWS NET phases after Oct 2024 from {recent.name}")

    print("\nEmpty values (a phase that wasn't published, or isn't visible yet):")
    empty = pd.DataFrame({"training": train[FEATURES].isna().sum(), "test": test[FEATURES].isna().sum()})
    print(empty[empty.sum(axis=1) > 0].to_string())

    print("\nAge of the newest phase, in months before the target (median).")
    print("Training rows by scenario, test rows by target: the two should match.")
    by_scenario = train.groupby(["scenario", "lead_months"])["last_age"].median().unstack()
    by_target = test.groupby(["target_month", "lead_months"])["last_age"].median().unstack()
    print(by_scenario.to_string())
    print(by_target.to_string())


if __name__ == "__main__":
    main()
