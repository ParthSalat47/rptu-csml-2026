"""Build region-by-month price features for Cameroon from World Bank RTFP market prices.

What it does:
  1. Loads only the prices that were actually collected (the plain item columns such as
     "maize"). The o_/h_/l_/c_/inflation_ columns are World Bank model estimates re-made
     in December 2026, so they are not used (README: "use data as it was at the time").
  2. Drops entry errors: a price more than 4 times above or below the item's typical price
     across markets (e.g. a 50 kg sack of rice entered as the price of 1 kg, Yaounde and
     Douala, April 2024), or more than 2 times off the same market's own typical price
     (e.g. one month of rice at 1,200 XAF in East markets that usually charge 450, March 2021).
  3. Compares each market with itself: the change in log price over 3 and 12 months.
     A market's last price may stand in for up to 2 missing months (it only looks back).
  4. Each region takes the median change across its markets. The "food basket" change is
     the average over the six items. A region with no prices of its own gets the national
     figure, and the matching "_from_national" column says so.
  5. The cutoff is built in: features_as_of(prices, month) first drops every price after
     `month` and does every other step after that, so no row can contain information from
     a later month.

Output: price_features_CM.csv, one row per region and month:
  region           region name as in areas.csv (ADMIN1), e.g. "Far North"
  data_month       the last month of prices used
  forecast_date    the forecast date this row is for (first day of the next month);
                   merge with tasks.csv on (region, forecast_date)
  n_markets        markets in the region with a price that month (one up to 2 months old counts)
  basket_change_3m, basket_change_12m   change in log price; 0.10 is about +10%
  rice_change_12m  the same for rice on its own. Maize is left out: in many months of
                   2018-2022 no market anywhere had maize prices 12 months apart, so the
                   column would be empty for ~40% of training rows (maize stays in the basket)
  *_from_national  True when the region had no prices of its own and the national figure
                   was used; the value is empty only if no market had a price either

Run:  py build_price_features.py          (needs pandas:  py -m pip install pandas)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRICE_FILE = "WorldBankDataset - CMR_RTFP_mkt_2007_2026-12-14.csv"
ITEMS = ["rice", "maize", "oil", "meat_beef", "fish_mackerel", "wheat_flour"]
FR_TO_EN = {"Adamaoua": "Adamawa", "Centre": "Centre", "Est": "East", "Extrême-Nord": "Far North",
            "Littoral": "Littoral", "Nord": "North", "Nord-Ouest": "Northwest", "Ouest": "West",
            "Sud": "South", "Sud-Ouest": "Southwest"}
REGIONS = sorted(FR_TO_EN.values())
MAX_RATIO = 4            # a price more than 4x off the item's typical price is an error,
MAX_RATIO_OWN = 2        # and so is one more than 2x off the same market's typical price
CARRY_MONTHS = 2         # a market's last price may stand in for this many missing months
FIRST_MONTH = "2018-01"  # the earliest training forecasts (Feb 2020, 4 months ahead) need 2019


def load_observed_prices(path):
    """One row per market, item and month with a collected price, as log prices."""
    df = pd.read_csv(path, usecols=["adm1_name", "mkt_name", "price_date"] + ITEMS,
                     encoding="utf-8-sig")
    df = df[df["mkt_name"] != "Market Average"]  # a national average, not a market
    regions = df["adm1_name"].map(FR_TO_EN)
    if regions.isna().any():
        unknown = sorted(set(df.loc[regions.isna(), "adm1_name"]))
        raise ValueError(f"Region names missing from FR_TO_EN: {unknown}")
    df = df.assign(region=regions, month=pd.to_datetime(df["price_date"]).dt.to_period("M"))
    long = df.melt(id_vars=["region", "mkt_name", "month"], value_vars=ITEMS,
                   var_name="item", value_name="price")
    long = long[long["price"] > 0]  # empty cell = not collected that month
    long = long.assign(log_price=np.log(long["price"]))
    return long[["region", "mkt_name", "item", "month", "log_price"]]


def features_as_of(prices, month):
    """Price features for every region at the end of `month`, using no price from later."""
    start = month - (12 + CARRY_MONTHS)
    window = prices[(prices["month"] >= start) & (prices["month"] <= month)]  # the cutoff

    # entry errors: compare each price with the item's median over all markets in the window,
    # and with the same market's own median if it has at least 3 prices in the window
    off_all = window["log_price"] - window.groupby("item")["log_price"].transform("median")
    own = window.groupby(["region", "mkt_name", "item"])["log_price"]
    off_own = (window["log_price"] - own.transform("median")).where(own.transform("size") >= 3, 0)
    window = window[(off_all.abs() <= np.log(MAX_RATIO)) & (off_own.abs() <= np.log(MAX_RATIO_OWN))]

    # one row per market and item, one column per month; carry prices forward, never back
    wide = (window.pivot_table(index=["region", "mkt_name", "item"], columns="month",
                               values="log_price")
                  .reindex(columns=pd.period_range(start, month, freq="M"))
                  .ffill(axis=1, limit=CARRY_MONTHS))
    now = wide[month]
    per_market = pd.DataFrame({"now": now,
                               "chg3": now - wide[month - 3],
                               "chg12": now - wide[month - 12]}).reset_index()

    # a region's change is the median over its markets; the national one, over all markets
    by_region = per_market.groupby(["region", "item"])[["chg3", "chg12"]].median()
    reg3 = by_region["chg3"].unstack("item").reindex(index=REGIONS, columns=ITEMS)
    reg12 = by_region["chg12"].unstack("item").reindex(index=REGIONS, columns=ITEMS)
    nat = per_market.groupby("item")[["chg3", "chg12"]].median().reindex(ITEMS)

    features = {  # name: (value for each region, national value)
        "basket_change_3m": (reg3.mean(axis=1), nat["chg3"].mean()),
        "basket_change_12m": (reg12.mean(axis=1), nat["chg12"].mean()),
        "rice_change_12m": (reg12["rice"], nat.loc["rice", "chg12"]),
    }
    n_markets = per_market.dropna(subset=["now"]).groupby("region")["mkt_name"].nunique()
    out = pd.DataFrame({"region": REGIONS,
                        "data_month": str(month),
                        "forecast_date": (month + 1).start_time.strftime("%Y-%m-%d"),
                        "n_markets": n_markets.reindex(REGIONS, fill_value=0).to_numpy()})
    for name, (regional, national) in features.items():
        out[name] = regional.fillna(national).to_numpy()
        out[name + "_from_national"] = regional.isna().to_numpy()
    return out


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build region-by-month price features.")
    parser.add_argument("--prices", type=Path, default=here / PRICE_FILE,
                        help="World Bank RTFP market file")
    parser.add_argument("--out", type=Path, default=here / "price_features_CM.csv",
                        help="where to write the features")
    args = parser.parse_args()

    prices = load_observed_prices(args.prices)
    months = pd.period_range(FIRST_MONTH, prices["month"].max(), freq="M")
    table = pd.concat([features_as_of(prices, m) for m in months], ignore_index=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    print(f"Wrote {len(table)} rows ({len(REGIONS)} regions x {len(months)} months, "
          f"{months[0]} to {months[-1]}) to {args.out}")


if __name__ == "__main__":
    main()
