"""Build 16 country-specific 4-asset panels for the country-block bootstrap.

For each home country j, we produce real-local-currency annual returns on:
    dom_eq_real    -- j's domestic equity
    intl_eq_real   -- cap-weighted (lagged total real GDP) aggregate of the
                      OTHER 15 countries' equity, converted to j's currency,
                      then deflated by j's CPI
    bond_real      -- j's long government bond
    bill_real      -- j's short government bill

Currency conversion identity for an investor in country j holding country i equity:
    1 + r_{i in j, nominal} = (1 + r_{i, LCU_i}) * (xrusd_i_lag / xrusd_i) * (xrusd_j / xrusd_j_lag)
    -- first two factors: equity return in USD; third: USD's appreciation vs LCU_j.
For j = USA (xrusd = 1 always) this collapses to the formula used in step 02.

The country-block bootstrap will draw (country, year-block) pairs uniformly,
treating each country as one possible realization of "what a developed-country
household experienced." Each country's panel is constructed independently here.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(r"E:\Portfolio-split\data")
EXCLUDE = {"Canada", "Ireland"}


def build_country_panel(j: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Return per-year real-LCU panel from country j's investor perspective."""
    # Home country's nominal inputs.
    home = raw[raw["country"] == j].sort_values("year")[
        ["year", "eq_tr", "bond_tr", "bill_rate", "cpi", "xrusd"]
    ].rename(columns={"eq_tr": "j_eq_nom", "bond_tr": "j_bond_nom",
                      "bill_rate": "j_bill_nom", "cpi": "j_cpi", "xrusd": "j_fx"}).copy()
    home["j_pi"] = home["j_cpi"].pct_change()
    home["j_fx_lag"] = home["j_fx"].shift(1)
    # Domestic real returns (home currency real).
    home["dom_eq_real"] = (1 + home["j_eq_nom"]) / (1 + home["j_pi"]) - 1
    home["bond_real"] = (1 + home["j_bond_nom"]) / (1 + home["j_pi"]) - 1
    home["bill_real"] = (1 + home["j_bill_nom"]) / (1 + home["j_pi"]) - 1

    # Foreign countries: 15 others.
    foreign = raw[(raw["country"] != j) & (~raw["country"].isin(EXCLUDE))].copy()
    foreign = foreign.sort_values(["country", "year"]).copy()
    foreign["i_fx_lag"] = foreign.groupby("country")["xrusd"].shift(1)
    foreign["rgdp_lag"] = foreign.groupby("country")["rgdp_total"].shift(1)
    # Equity return in country i's LCU, then in USD nominal.
    foreign["i_usd_nom"] = (1 + foreign["eq_tr"]) * (foreign["i_fx_lag"] / foreign["xrusd"]) - 1
    # Then in country j's LCU nominal.
    fx_j = home[["year", "j_fx", "j_fx_lag", "j_pi"]]
    foreign = foreign.merge(fx_j, on="year", how="left")
    foreign["j_currency_factor"] = foreign["j_fx"] / foreign["j_fx_lag"]
    foreign["r_in_j_nom"] = (1 + foreign["i_usd_nom"]) * foreign["j_currency_factor"] - 1
    foreign["r_in_j_real"] = (1 + foreign["r_in_j_nom"]) / (1 + foreign["j_pi"]) - 1

    # Cap-weighted aggregate per year, weights = prior-year total real GDP.
    obs = foreign.dropna(subset=["r_in_j_real", "rgdp_lag"])
    intl = obs.groupby("year").apply(
        lambda g: pd.Series({
            "intl_eq_real": np.average(g["r_in_j_real"], weights=g["rgdp_lag"]),
            "n_foreign": len(g),
        }),
        include_groups=False,
    ).reset_index()

    panel = home[["year", "dom_eq_real", "bond_real", "bill_real"]].merge(
        intl, on="year", how="inner"
    )
    panel = panel.dropna(subset=["dom_eq_real", "intl_eq_real", "bond_real", "bill_real"])
    panel["home_country"] = j
    return panel[["home_country", "year", "dom_eq_real", "intl_eq_real",
                  "bond_real", "bill_real", "n_foreign"]]


def main() -> None:
    raw = pd.read_excel(DATA / "JSTdatasetR6.xlsx", sheet_name="Sheet1")
    raw = raw.sort_values(["country", "year"]).reset_index(drop=True)
    raw["rgdp_total"] = raw["rgdpmad"] * raw["pop"]

    homes = sorted(set(raw["country"].unique()) - EXCLUDE)
    print(f"Building panels for {len(homes)} home countries: {homes}")
    print()

    panels = []
    for j in homes:
        p = build_country_panel(j, raw)
        panels.append(p)
        s_eq = p["dom_eq_real"]
        s_intl = p["intl_eq_real"]
        s_bond = p["bond_real"]
        print(f"  {j:13s}  yrs {len(p):3d}  range {int(p['year'].min())}-{int(p['year'].max())}  "
              f"dom_eq geo {np.expm1(np.log1p(s_eq).mean())*100:5.2f}%  "
              f"intl_eq geo {np.expm1(np.log1p(s_intl).mean())*100:5.2f}%  "
              f"bond geo {np.expm1(np.log1p(s_bond).mean())*100:5.2f}%")

    all_panels = pd.concat(panels, ignore_index=True)
    all_panels.to_parquet(DATA / "country_panels.parquet", index=False)
    print()
    print(f"Saved {len(all_panels):,} country-year rows -> {DATA / 'country_panels.parquet'}")

    # USA cross-check vs step 02 output.
    print()
    print("=== USA cross-check vs step 02 output (should match exactly) ===")
    us_new = all_panels[all_panels["home_country"] == "USA"]
    us_old = pd.read_parquet(DATA / "returns_panel.parquet")
    cmp = us_new.merge(us_old.rename(columns={
        "us_eq_real": "us_eq_old", "intl_eq_real": "intl_old",
        "us_bond_real": "bond_old", "us_bill_real": "bill_old"}), on="year")
    diffs = pd.DataFrame({
        "max_abs_dom_eq_diff": (cmp["dom_eq_real"] - cmp["us_eq_old"]).abs().max(),
        "max_abs_intl_diff": (cmp["intl_eq_real"] - cmp["intl_old"]).abs().max(),
        "max_abs_bond_diff": (cmp["bond_real"] - cmp["bond_old"]).abs().max(),
    }, index=[0])
    print(diffs.to_string(index=False))

    # Correlations within each country.
    print()
    print("=== dom_eq vs intl_eq correlation, by home country ===")
    for j in homes:
        p = all_panels[all_panels["home_country"] == j]
        c = p["dom_eq_real"].corr(p["intl_eq_real"])
        print(f"  {j:13s}  corr = {c:.2f}  ({len(p)} yrs)")

    # Pooled stats across all 16 country panels.
    print()
    print("=== Pooled moments across all 16 country-year observations ===")
    print(f"  Total country-year obs: {len(all_panels):,}")
    for col in ["dom_eq_real", "intl_eq_real", "bond_real", "bill_real"]:
        s = all_panels[col]
        arith = s.mean() * 100
        sd = s.std() * 100
        # geo across all country-years (treat as one big sample)
        geo = (np.expm1(np.log1p(s).mean())) * 100
        print(f"  {col:14s}  arith {arith:6.2f}%  geo {geo:6.2f}%  sd {sd:6.2f}%")


if __name__ == "__main__":
    main()
