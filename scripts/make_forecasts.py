"""
Step 9: freeze the chosen model and forecast the 1,536 test tasks.

What it does
  1. Trains the chosen model once, on every row of training_rows_CM.csv: the rounds from
     Jun 2020 to Oct 2024, in all 4 scenarios. It stops with an error if any training row
     has a target month or forecast date after Dec 2024 (the training cutoff).
  2. Forecasts every row of test_rows_CM.csv. Each test row holds only what was known on
     its forecast date (the input cutoff; build_training_rows.py makes sure of that).
  3. Writes the forecasts in the benchmark's format: forecast_date, fnid, target_month and
     p1..p5, one row per task in tasks_CM.csv, in the same order.
  4. Checks the file twice: with our own checks (every task exactly once, every
     probability between 0.001 and 1, every row summing to 1), then with Asim's
     validate_submission.py (copied to ASIM_DATA).

The model
"history + ML2 + relative prices" from logistic_model.py: a multinomial logistic
regression on the FEWS NET phase history, FEWS NET's ML2 projection and the price changes
relative to the national change. We chose it on the 2021-24 backtest: it was the best
model in 2021-22, and it uses our price data (history + ML2 was best in 2023-24). To
switch, set MODEL to another name from VARIANTS in logistic_model.py.

The newest FEWS NET phases
The test rows know the phases of Oct 2025, Feb 2026 and Jun 2026 from
fewsnet_cs_recent_CM.csv (Task 1, the teammates' task). They are inputs only; training
stops at Oct 2024. If the test rows were built without that file, the script calls the
forecasts provisional.

Output: submissions/3B-prices/forecasts.csv. Asim's README asks each group for a folder
        submissions/<team>/ with forecasts.csv and model.yaml; 3B-prices follows
        Group 3A's 3A-climate. model.yaml is written by hand: update it if MODEL changes.
Run:    py scripts/make_forecasts.py   (after scripts/build_training_rows.py; takes a few seconds)
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from baselines import FLOOR, P_COLS
from logistic_model import NUMBERS, PRICES, RELATIVE_PRICES, VARIANTS, PhaseModel

ROOT = Path(__file__).resolve().parent.parent  # the repo root (this script is in scripts/)
OUTPUTS = ROOT / "outputs"  # the CSVs our scripts write
MODEL = "history + ML2 + relative prices"
TEAM = "3B-prices"
KEY = ["forecast_date", "fnid", "target_month"]
TRAINING_CUTOFF = pd.Period("2024-12", "M")
NEWEST_TRAINING_ROUND = pd.Period("2024-10", "M")  # truth_train ends here


def train(rows, model=MODEL):
    """The chosen model, trained on all training rows."""
    months = pd.PeriodIndex(rows["target_month"], freq="M")
    dates = pd.to_datetime(rows["forecast_date"]).dt.to_period("M")
    if months.max() > TRAINING_CUTOFF or dates.max() > TRAINING_CUTOFF:
        raise ValueError("some training rows are after the training cutoff (31 Dec 2024)")
    return PhaseModel(*VARIANTS[model]).fit(rows)


def outside_training_range(rows, fitted):
    """How many rows have a number the model caps, per input (only inputs with any)."""
    cols = [c for c in NUMBERS if c not in PRICES + RELATIVE_PRICES] + list(fitted.prices)
    low, high = fitted.ranges.loc["min", cols], fitted.ranges.loc["max", cols]
    counts = ((rows[cols] < low) | (rows[cols] > high)).sum()
    return counts[counts > 0]


def newest_known_round(rows):
    """The newest FEWS NET round any of these rows knows."""
    newest = pd.PeriodIndex(rows["target_month"], freq="M") - rows["last_age"].to_numpy()
    return newest.max()


def check(forecasts, tasks, tolerance):
    """Problems with the forecasts, as a list of messages (empty if there are none)."""
    problems = []
    if list(forecasts.columns) != KEY + P_COLS:
        problems.append(f"the columns are {list(forecasts.columns)}")
        return problems
    if not forecasts[KEY].reset_index(drop=True).equals(tasks[KEY].reset_index(drop=True)):
        problems.append("the rows don't match tasks_CM.csv one to one, in the same order")
    p = forecasts[P_COLS]
    if p.isna().any().any():
        problems.append("some probabilities are empty")
    if (p < FLOOR).any().any() or (p > 1).any().any():
        problems.append("some probabilities are below 0.001 or above 1")
    if (p.sum(axis=1) - 1).abs().max() > tolerance:
        problems.append("some rows don't sum to 1")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Train the chosen model and forecast the test tasks.")
    parser.add_argument("--train", default=OUTPUTS / "training_rows_CM.csv")
    parser.add_argument("--test", default=OUTPUTS / "test_rows_CM.csv")
    parser.add_argument("--tasks", default=ROOT / "ASIM_DATA" / "tasks_CM.csv")
    parser.add_argument("--out", default=ROOT / "submissions" / TEAM / "forecasts.csv")
    args = parser.parse_args()

    train_rows = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    tasks = pd.read_csv(args.tasks, dtype=str)

    fitted = train(train_rows)
    rounds = pd.PeriodIndex(train_rows["target_month"], freq="M")
    print(f'Trained "{MODEL}" on {len(train_rows):,} training rows '
          f"(rounds {rounds.min()} to {rounds.max()}).")

    pred = pd.concat([test[KEY + ["last_phase"]], fitted.predict(test)], axis=1)
    forecasts = tasks[KEY].merge(pred, on=KEY, how="left", validate="one_to_one")
    problems = check(forecasts[KEY + P_COLS], tasks, tolerance=1e-9)
    if problems:
        raise RuntimeError("; ".join(problems))

    capped = outside_training_range(test, fitted)
    print(f"Forecast {len(forecasts):,} tasks. Test values outside the training range "
          "(the model caps them): "
          + (", ".join(f"{c} in {n} rows" for c, n in capped.items()) or "none"))

    # A quick look: the average probability per phase, and how often the most likely
    # phase is not the newest phase the row knows (a forecast of change)
    p = forecasts[P_COLS]
    look = p.groupby(forecasts["target_month"]).mean()
    change = (p.to_numpy().argmax(axis=1) + 1) != forecasts["last_phase"].to_numpy()
    look["forecasts a change"] = pd.Series(change).groupby(forecasts["target_month"].to_numpy()).mean()
    look.index.name = None
    print("\nAverage probabilities by target month:")
    print(look.map("{:.3f}".format).to_string())

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    forecasts[KEY + P_COLS].to_csv(out, index=False, float_format="%.6f")

    # Check the file as written (rounded to 6 decimals), then with Asim's checker
    written = pd.read_csv(out, dtype={c: str for c in KEY})
    problems = check(written, tasks, tolerance=1e-5)
    if problems:
        raise RuntimeError("the written file: " + "; ".join(problems))
    validator = ROOT / "ASIM_DATA" / "validate_submission.py"
    result = subprocess.run([sys.executable, str(validator), str(out), str(args.tasks)],
                            capture_output=True, text=True)
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"\nWrote {shown}. Our checks passed. Asim's validate_submission.py says:\n  "
          + result.stdout.strip().replace("\n", "\n  "))
    if result.returncode != 0:
        raise SystemExit(1)

    newest = newest_known_round(test)
    if newest <= NEWEST_TRAINING_ROUND:
        print(f"\nProvisional: the newest FEWS NET phase in the test rows is {newest}. When Task 1 "
              "(the teammates' task) delivers fewsnet_cs_recent_CM.csv, rerun "
              "build_training_rows.py, then this script.")


if __name__ == "__main__":
    main()
