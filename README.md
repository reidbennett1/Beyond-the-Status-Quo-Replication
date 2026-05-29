# Beyond the Status Quo — Replication

A laptop-scale replication of the core finding of **Anarkulova, Cederburg & O'Doherty,
"Beyond the Status Quo: A Critical Assessment of Lifecycle Investment Advice"**
([SSRN 4590406](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4590406)), using
free public data instead of the paper's commercial 39-country monthly panel.

The paper challenges two tenets of lifecycle investing — diversify across stocks *and bonds*,
and de-risk into bonds with age — and finds that an age-invariant, all-equity portfolio of
~**33% domestic / 67% international** stocks dominates target-date and balanced strategies on
wealth, retirement income, capital preservation, and bequests.

This project asks: **does that result reproduce on a laptop with free annual data?** Short
answer: the qualitative finding reproduces clearly; absolute magnitudes run rosier (see Caveats).

## Result

300,000 simulated couples, common random numbers, real USD:

| Strategy | Wealth at ret. ($MM) | Replacement | Ruin % | Median bequest ($MM) |
|---|---|---|---|---|
| 100% Bills | 0.31 | 0.56 | 30.7 | 0.07 |
| 100% Domestic equity | 1.09 | 1.05 | 14.7 | 0.89 |
| Balanced 60/40 | 0.78 | 0.86 | 13.9 | 0.63 |
| Target-date glidepath | 1.00 | 1.00 | 13.1 | 0.75 |
| 50/50 dom/intl equity | 1.43 | 1.29 | 5.3 | 2.14 |
| **33/67 dom/intl equity** | **1.56** | **1.38** | **4.3** | **2.53** |

The diversified all-equity portfolio dominates every benchmark on every metric, and is **~3×
safer than the target-date fund** on ruin probability (4.3% vs 13.1%) — matching the paper's
~3× ratio (6.7% vs 19.7%). An all-equity ridge sweep places the minimum-ruin / maximum-downside
region at ~75–80% international, bracketing the paper's 67%.

## Data

Uses the free [Jordà-Schularick-Taylor Macrohistory Database, Release 6](https://www.macrohistory.net/database/)
(18 advanced economies, 1870–2020, annual). **The data is not redistributed here** (license
terms). Download it yourself:

```bash
mkdir -p data
curl -L -A "Mozilla/5.0" -o data/JSTdatasetR6.xlsx \
  "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx?t=1763503850"
```

Canada and Ireland are dropped (no equity total-return series in JST — a known limitation; both
were excluded from the foundational *Rate of Return on Everything* paper too), leaving **16 countries**.

## Methodology

- **Country-specific panels** (`03`): for each of 16 home countries, build domestic equity,
  international equity (GDP-weighted basket of the other 15, converted to the home currency and
  deflated by home CPI), bonds, and bills — all real, local-currency.
- **Country-block bootstrap** (`04`): stationary block bootstrap (Politis–Romano), geometric mean
  block length 10 years, circular wrap, blocks drawn within a single country to preserve the joint
  currency/inflation lens. This mirrors the paper's cross-country stitching of local-real returns.
- **Lifecycle model** (`05`): a couple saves 10% of flat real income (ages 25–64), withdraws via the
  4% rule in retirement, with Gompertz mortality calibrated to SSA-like life expectancy and flat
  Social Security. Common random numbers across strategies for fair comparison.
- **Strategy grid** (`06`): benchmark comparison + all-equity ridge sweep.

## Scripts

| Script | Purpose |
|---|---|
| `01_load_and_sanity_check.py` | Load JST, reconstruct real returns, sanity-check vs RORE |
| `02_build_panel.py` | Single US-investor 4-asset real-USD panel |
| `03_build_country_panels.py` | 16 country-specific panels |
| `04_bootstrap.py` | Country-block bootstrap + validation suite |
| `04b_bootstrap_checks.py` | Multi-horizon + single-country discriminating checks |
| `05_lifecycle.py` | Lifecycle simulation engine |
| `06_strategy_grid.py` | Strategy comparison + ridge sweep |

Run them in order after downloading the data:

```bash
pip install -r requirements.txt
python scripts/01_load_and_sanity_check.py
# ... through 06
```

## Caveats

- **Absolute levels run ~1.5× rosier than the paper.** The dominant cause is the block bootstrap
  breaking >10-year mean reversion (measured ~18–20% high at the 30-year horizon), plus JST's return
  level (~7% real equity, ~1.8pp above Dimson-Marsh-Staunton). This is a *level* effect that hits all
  equity-heavy strategies proportionally, so the **rankings** — the actual finding — are unaffected.
  Country composition (US over-weighting) was tested and is *not* a material driver.
- **Annual, not monthly** — cannot reproduce the paper's within-year drawdown panels.
- **16 vs 39 countries** — less country-tail diversity.
- Our optimum sits slightly more international than the paper's (~25% vs 33% domestic), driven by a
  real ~2pp pooled international-minus-domestic return gap (a diversification effect, verified not to
  be a hyperinflation artifact).
- The welfare / certainty-equivalent calculation (the paper's "63% more savings" result) is **not yet
  implemented** — it requires calibrating the CRRA + bequest utility and a savings-rate solver.

## Disclaimer

Educational replication, not investment advice. Outcomes depend heavily on modeling assumptions and
historical data that may not repeat.
