"""
Task 1: FEWS NET's newest phases for Cameroon (Oct 2025, Feb 2026 and Jun 2026).

truth_train_CM.csv stops in October 2024. FEWS NET has published three rounds since then
that our later forecasts may read as the "last known phase" (rule 2 of the benchmark).
They must never be used to train, tune or check a model (rule 1).

What it does
  1. Downloads FEWS NET's phase data for Cameroon (free, no login).
  2. Drops every period after June 2026 straight away. October 2026 is a test answer and
     no forecast needs it, so its phases are never kept, printed or saved.
  3. Keeps the current situation (scenario CS) of the 96 task areas. For each round it
     takes the report written in the round's own first month, because later reports can
     overlap. An empty phase means "not classified": it is listed as missing, never
     treated as Phase 1.
  4. Checks the method: the same code must reproduce every row of truth_train_CM.csv
     (all columns, Feb 2020 to Oct 2024). If anything differs, it stops and writes nothing.
  5. Writes ASIM_DATA/fewsnet_cs_recent_CM.csv with the same columns as truth_train_CM.csv.
     build_training_rows.py finds it there and adds it to the test rows only.

Needs only Python itself, no packages.
Run:    py scripts/fetch_recent_fewsnet_cs.py
        (--raw FILE reads an already downloaded ipcphase.csv instead)
Source: FEWS NET, https://fdw.fews.net/api/ipcphase.csv?country_code=CM
"""

import argparse
import csv
import io
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the repo root (this script is in scripts/)
DATA = ROOT / "ASIM_DATA"
URL = "https://fdw.fews.net/api/ipcphase.csv?country_code=CM"
RECENT = ["2025-10", "2026-02", "2026-06"]
LAST_MONTH = "2026-06"  # nothing later is ever kept


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def current_situations(text, areas):
    """One row per area and round, in truth_train's columns, up to LAST_MONTH."""
    found = {}
    for r in csv.DictReader(io.StringIO(text)):
        month = r["projection_start"][:7]
        if not month or month > LAST_MONTH:
            continue
        if (r["scenario"] != "CS" or r["fnid"] not in areas
                or r["data_usage_policy"] == "Private"
                or r["classification_scale"] == "IPC Highest Household"
                or r["reporting_date"][:7] != month  # not the round's own report
                or r["value"] == ""):  # not classified
            continue
        phase = float(r["value"])
        if phase not in (1, 2, 3, 4, 5):
            raise ValueError(f"{r['fnid']} {month}: unexpected phase {r['value']}")
        row = {"country_code": r["country_code"],
               "fnid": r["fnid"],
               "geographic_unit_name": r["geographic_unit_name"],
               "unit_type": r["unit_type"],
               "target_month": month,
               "phase": str(int(phase)),
               "assistance": str(r["is_allowing_for_assistance"].lower() == "true"),
               "reporting_date": r["reporting_date"],
               "area_in_test_set": "True",
               "fnid_current": r["fnid"],
               "link": "same_fnid"}
        if found.setdefault((r["fnid"], month), row) != row:
            raise ValueError(f"{r['fnid']} {month}: two reports that disagree")
    return found


def check_against_truth(found, truth):
    """Stop unless the method gives exactly the rows of truth_train_CM.csv."""
    expected = {(r["fnid"], r["target_month"]): r for r in truth}
    last = max(month for _, month in expected)
    ours = {k: r for k, r in found.items() if k[1] <= last}
    wrong = [k for k in expected.keys() | ours.keys() if expected.get(k) != ours.get(k)]
    if wrong:
        raise SystemExit(f"Check failed: {len(wrong)} rows differ from truth_train_CM.csv, "
                         f"e.g. {sorted(wrong)[:3]}. Nothing written.")
    recent_years = sum(month >= "2023" for _, month in expected)
    print(f"Check passed: all {len(expected):,} rows of truth_train_CM.csv reproduced exactly "
          f"({recent_years} of them from 2023-24).")


def main():
    parser = argparse.ArgumentParser(description="Get FEWS NET's newest phases for Cameroon.")
    parser.add_argument("--raw", help="an already downloaded ipcphase.csv for Cameroon")
    parser.add_argument("--out", default=DATA / "fewsnet_cs_recent_CM.csv")
    args = parser.parse_args()

    if args.raw:
        text = Path(args.raw).read_text(encoding="utf-8-sig")
    else:
        print("Downloading from FEWS NET (about 14 MB) ...")
        with urllib.request.urlopen(URL, timeout=600) as response:
            text = response.read().decode("utf-8-sig")

    areas = {r["fnid"] for r in read_csv(DATA / "areas_CM.csv")}
    truth = read_csv(DATA / "truth_train_CM.csv")
    found = current_situations(text, areas)
    check_against_truth(found, truth)

    rows = []
    for month in RECENT:
        got = [found[a, month] for a in sorted(areas) if (a, month) in found]
        missing = sorted(a for a in areas if (a, month) not in found)
        phases = Counter(r["phase"] for r in got)
        print(f"{month}: {len(got)} of {len(areas)} areas; "
              + ", ".join(f"Phase {p}: {n}" for p, n in sorted(phases.items()))
              + (f"; missing: {', '.join(missing)}" if missing else ""))
        rows += got

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(truth[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
