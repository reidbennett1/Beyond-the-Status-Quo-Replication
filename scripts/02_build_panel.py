"""Build the four-asset real-USD return panel for the US-investor lifecycle model.

Output columns (year-indexed):
    us_eq_real    -- US domestic equity, real USD
    intl_eq_real  -- Cap-weighted aggregate of 15 non-US developed countries,
                     in real USD from a US investor's perspective
    us_bond_real  -- US long government bond, real USD
    us_bill_real  -- US short government bill, real USD

Design notes:
- 16 countries: JST R6 minus Canada and Ireland (no eq_tr in JST -- known
  limitation; both excluded from the foundational RORE 2019 paper as well).
- "Cap weights" proxied by total real GDP (Maddison real GDP per capita * pop)
  using prior-year GDP so weights at year t are predetermined (no look-ahead).
  GDP-weighting is a standard long-run proxy for market-cap-weighting when
  historical market-cap data isn't available; sensitivity test deferred.
- USD return on foreign equity for year t:
      r_USD = (1 + r_LCU) * (xrusd_{t-1} / xrusd_t) - 1
  where xrusd is LCU-per-USD. Higher xrusd = LCU depreciated = lower USD return.
- Real USD return = (1 + r_USD_nominal) / (1 + US_CPI_inflation) - 1.
- Years where any required input is missing are dropped from the aggregate
  for that year (weights renormalize over countries with data).
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(r"E:\Portfolio-split\data")
EXCLUDE = {"Canada", "Ireland"}  # No eq_tr in JST.


def main() -> None:
    raw = pd.read_excel(DATA / "JSTdatasetR6.xlsx", sheet_name="Sheet1")
    raw = raw.sort_values(["country", "year"]).reset_index(drop=True)

    # Total real GDP in comparable units (Maddison 1990 international $) = per-capita * population.
    raw["rgdp_total"] = raw["rgdpmad"] * raw["pop"]

    # US series and US CPI for deflating foreign nominal-USD returns.
    us = raw[raw["country"] == "USA"][
        ["year", "eq_tr", "bond_tr", "bill_rate", "cpi"]
    ].rename(columns={"eq_tr": "us_eq_nom", "bond_tr": "us_bond_nom",
                      "bill_rate": "us_bill_nom", "cpi": "us_cpi"}).reset_index(drop=True)
    us["us_pi"] = us["us_cpi"].pct_change()

    # US real returns: nominal in USD already, deflate by US CPI.
    us["us_eq_real"] = (1 + us["us_eq_nom"]) / (1 + us["us_pi"]) - 1
    us["us_bond_real"] = (1 + us["us_bond_nom"]) / (1 + us["us_pi"]) - 1
    us["us_bill_real"] = (1 + us["us_bill_nom"]) / (1 + us["us_pi"]) - 1

    # Non-US: build per-country USD-real equity return.
    non_us = raw[(~raw["country"].isin(EXCLUDE)) & (raw["country"] != "USA")].copy()
    non_us["xrusd_lag"] = non_us.groupby("country")["xrusd"].shift(1)
    non_us["rgdp_lag"] = non_us.groupby("country")["rgdp_total"].shift(1)
    # USD nominal return on equity for foreign country i in year t.
    non_us["eq_usd_nom"] = (1 + non_us["eq_tr"]) * (non_us["xrusd_lag"] / non_us["xrusd"]) - 1
    # Deflate by US CPI (US investor's home inflation).
    non_us = non_us.merge(us[["year", "us_pi"]], on="year", how="left")
    non_us["eq_usd_real"] = (1 + non_us["eq_usd_nom"]) / (1 + non_us["us_pi"]) - 1

    # Cap-weighted aggregate per year.
    obs = non_us.dropna(subset=["eq_usd_real", "rgdp_lag"]).copy()
    obs["weight_num"] = obs["rgdp_lag"]
    yearly = obs.groupby("year").apply(
        lambda g: pd.Series({
            "intl_eq_real": np.average(g["eq_usd_real"], weights=g["weight_num"]),
            "n_countries": len(g),
            "top_country": g.loc[g["weight_num"].idxmax(), "country"],
            "top_weight": g["weight_num"].max() / g["weight_num"].sum(),
        }),
        include_groups=False,
    ).reset_index()

    # Assemble final panel.
    panel = us[["year", "us_eq_real", "us_bond_real", "us_bill_real"]].merge(
        yearly[["year", "intl_eq_real", "n_countries"]], on="year", how="inner"
    )
    # Reorder: domestic, intl, bond, bill.
    panel = panel[["year", "us_eq_real", "intl_eq_real", "us_bond_real",
                   "us_bill_real", "n_countries"]].dropna(
        subset=["us_eq_real", "intl_eq_real", "us_bond_real", "us_bill_real"]
    ).reset_index(drop=True)

    panel.to_parquet(DATA / "returns_panel.parquet", index=False)
    print(f"Panel saved -> {DATA / 'returns_panel.parquet'}")
    print(f"Rows: {len(panel)}   Year range: {panel['year'].min()}-{panel['year'].max()}")
    print()

    # Sanity report.
    # NOTE on benchmark: JST/RORE equity returns run ~7% real, ~1.8pp ABOVE
    # Dimson-Marsh-Staunton (~5.1%) -- a documented dataset difference. Compare
    # our levels to RORE (~7%), NOT DMS. Per-country US/UK match RORE exactly.
    print("=== Annualized real-USD returns over the full sample ===")
    for col in ["us_eq_real", "intl_eq_real", "us_bond_real", "us_bill_real"]:
        s = panel[col]
        arith = s.mean() * 100
        geo = (np.expm1(np.log1p(s).mean())) * 100
        sd = s.std() * 100
        print(f"  {col:14s}  arith {arith:6.2f}%   geo {geo:6.2f}%   sd {sd:6.2f}%   n={len(s)}")
    print()

    print("=== Pairwise correlations of real-USD returns ===")
    print(panel[["us_eq_real", "intl_eq_real", "us_bond_real", "us_bill_real"]].corr().round(2).to_string())
    print()

    print("=== Cap-weight snapshot: top non-US country and its weight share ===")
    snap = yearly[yearly["year"].isin([1900, 1925, 1950, 1975, 2000, 2015])][
        ["year", "n_countries", "top_country", "top_weight"]
    ]
    snap["top_weight"] = (snap["top_weight"] * 100).round(1).astype(str) + "%"
    print(snap.to_string(index=False))
    print()

    print("=== Worst years for each series (top-5 drawdown years, real USD) ===")
    for col in ["us_eq_real", "intl_eq_real", "us_bond_real"]:
        worst = panel.nsmallest(5, col)[["year", col]]
        worst[col] = (worst[col] * 100).round(1).astype(str) + "%"
        print(f"  {col}:")
        print(worst.to_string(index=False))
    print()

    print("=== Number of contributing countries over time ===")
    cnt = panel.groupby(panel["year"] // 10 * 10)["n_countries"].agg(["min", "max", "mean"]).round(1)
    print(cnt.to_string())


if __name__ == "__main__":
    main()
