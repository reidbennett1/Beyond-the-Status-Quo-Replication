"""Load JST Macrohistory R6 and sanity-check the asset-return panel.

Goal: confirm we have what we need to replicate "Beyond the Status Quo" with
17-country annual data (we'll drop Ireland to match the original 17-country
RORE panel, since Ireland was added in R6 and has shorter history).

Checks:
1. Country list and year coverage
2. Required columns present (eq_tr_real, bond_tr_real, bill_rate, cpi, xrusd)
3. Real-return reconstruction matches published RORE stylized facts
   (global real equity ~7%/yr, real bond ~2.5%/yr, real bill ~1%/yr, 1870-2015)
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(r"E:\Portfolio-split\data\JSTdatasetR6.xlsx")
OUT = Path(r"E:\Portfolio-split\data")


def geom_mean(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) == 0:
        return np.nan
    return np.expm1(np.log1p(x).mean())


def main() -> None:
    df = pd.read_excel(DATA, sheet_name="Sheet1")
    print(f"Rows: {len(df):,}   Columns: {len(df.columns)}")
    print(f"Year range: {df['year'].min()}-{df['year'].max()}")
    print(f"Countries ({df['country'].nunique()}): {sorted(df['country'].unique())}")
    print()

    # Required series for the lifecycle model.
    # JST naming: eq_tr (nominal equity total return), bond_tr (nominal bond TR),
    # bill_rate (nominal bill yield), cpi (price level), xrusd (LCU per USD).
    required = ["eq_tr", "bond_tr", "bill_rate", "cpi", "xrusd"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"MISSING REQUIRED COLUMNS: {missing}")
        print("Available cols sample:", [c for c in df.columns if c not in {"year", "country", "iso", "ifs"}][:40])
        return
    print(f"Required columns present: {required}")
    print()

    # Inflation per country, year-over-year.
    df = df.sort_values(["country", "year"]).reset_index(drop=True)
    df["pi"] = df.groupby("country")["cpi"].pct_change()

    # Real returns. eq_tr and bond_tr are nominal local-currency total returns
    # expressed as decimals (e.g., 0.07 = 7%). Convert to real via (1+r)/(1+pi)-1.
    df["eq_real"] = (1 + df["eq_tr"]) / (1 + df["pi"]) - 1
    df["bond_real"] = (1 + df["bond_tr"]) / (1 + df["pi"]) - 1
    df["bill_real"] = (1 + df["bill_rate"]) / (1 + df["pi"]) - 1

    # RORE published window for comparison: 1870-2015.
    rore = df[(df["year"] >= 1870) & (df["year"] <= 2015)].copy()

    print("=== Real returns by country, 1870-2015 (geometric mean, %) ===")
    print("(Compare to Jorda et al. 2019 'Rate of Return on Everything' Table II)")
    rows = []
    for c, g in rore.groupby("country"):
        rows.append({
            "country": c,
            "n_yrs": g["eq_real"].notna().sum(),
            "first": int(g.loc[g["eq_real"].notna(), "year"].min()) if g["eq_real"].notna().any() else None,
            "eq_real_geo": 100 * geom_mean(g["eq_real"]),
            "bond_real_geo": 100 * geom_mean(g["bond_real"]),
            "bill_real_geo": 100 * geom_mean(g["bill_real"]),
        })
    by_country = pd.DataFrame(rows).set_index("country")
    print(by_country.round(2).to_string())
    print()

    # Cross-country pooled averages (equal-weighted across countries).
    pooled = by_country[["eq_real_geo", "bond_real_geo", "bill_real_geo"]].mean()
    print("=== Pooled equal-weighted across 17/18 countries, 1870-2015 ===")
    print(pooled.round(2).to_string())
    print()
    print("RORE 2019 paper published averages (16-country pool, 1870-2015):")
    print("  Equity real:  ~6.9%   |   Bond real:  ~2.5%   |   Bill real:  ~0.9%")
    print()

    # Coverage check - how complete is the panel?
    print("=== Coverage: years with all four returns observed, by country ===")
    full = df.dropna(subset=["eq_real", "bond_real", "bill_real", "xrusd"])
    cov = full.groupby("country").agg(
        first_yr=("year", "min"),
        last_yr=("year", "max"),
        n_obs=("year", "count"),
    )
    print(cov.to_string())
    print(f"\nTotal country-years with all four series: {len(full):,}")
    print(f"vs. paper's ~31,000 country-months (~2,600 country-years).")

    # Save processed panel for downstream use.
    out_cols = ["country", "year", "eq_tr", "bond_tr", "bill_rate", "cpi", "pi",
                "xrusd", "eq_real", "bond_real", "bill_real"]
    df[out_cols].to_parquet(OUT / "jst_panel.parquet", index=False)
    print(f"\nSaved processed panel -> {OUT / 'jst_panel.parquet'}")


if __name__ == "__main__":
    main()
