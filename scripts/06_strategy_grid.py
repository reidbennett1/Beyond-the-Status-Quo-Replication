"""Compare strategies on a shared scenario set + sweep the all-equity ridge.

Two outputs:
  A. Benchmark comparison table (paper Table IV / Figure 5 analog):
     bills, 100% domestic, balanced 60/40, TDF glidepath, 50/50, 33/67.
  B. All-equity ridge sweep: dom weight 0..100% by 5% (intl = 1 - dom),
     showing how ruin probability / downside wealth / bequest vary, to locate
     the region the data favors (utility-free; the welfare/CE calc is later).

All strategies are evaluated on ONE shared scenario (common random numbers).
"""

from pathlib import Path
import numpy as np
import importlib.util

SPEC = importlib.util.spec_from_file_location(
    "lifecycle05", str(Path(r"E:\Portfolio-split\scripts\05_lifecycle.py")))
lc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lc)

MAX_YEARS = lc.MAX_YEARS
AGE_START = lc.AGE_START


def tdf_weights() -> np.ndarray:
    """Vanguard-style target-date glidepath, by year-of-life index.

    Equity share: 90% to age 40, glide to 50% at 65, to 30% by 72, hold.
    Within equity: 60% domestic / 40% international. Non-equity: all bonds.
    (Paper notes status-quo TDFs sit near ~17-30% equity through retirement.)
    """
    w = np.zeros((MAX_YEARS, 4))
    for y in range(MAX_YEARS):
        age = AGE_START + y
        if age <= 40:
            eq = 0.90
        elif age <= 65:
            eq = 0.90 + (0.50 - 0.90) * (age - 40) / (65 - 40)
        elif age <= 72:
            eq = 0.50 + (0.30 - 0.50) * (age - 65) / (72 - 65)
        else:
            eq = 0.30
        w[y] = [eq * 0.60, eq * 0.40, 1 - eq, 0.0]
    return w


def summarize(res: dict) -> dict:
    W, B = res["wealth_at_ret"], res["bequest"]
    return {
        "wealth_mean": W.mean() / 1e6,
        "wealth_p5": np.percentile(W, 5) / 1e6,
        "repl_mean": res["replacement"].mean(),
        "ruin_pct": res["ruined"].mean() * 100,
        "beq_mean": B.mean() / 1e6,
        "beq_med": np.median(B) / 1e6,
    }


def main():
    rng = np.random.default_rng(20260528)
    n_paths = 300_000
    scenario = lc.draw_scenario(n_paths=n_paths, rng=rng)
    print(f"Shared scenario: {n_paths:,} couples, common random numbers.\n")

    strategies = {
        "Bills (0/0/0/100)":      lc.const_weights((0, 0, 0, 1)),
        "100% Domestic":          lc.const_weights((1, 0, 0, 0)),
        "Balanced 60/40":         lc.const_weights((0.60, 0, 0.40, 0)),
        "TDF glidepath":          tdf_weights(),
        "50/50 dom/intl eq":      lc.const_weights((0.50, 0.50, 0, 0)),
        "33/67 dom/intl eq":      lc.const_weights((0.33, 0.67, 0, 0)),
    }

    print("=== A. Benchmark comparison (real $MM, common scenario) ===")
    hdr = f"{'strategy':22s} {'W_mean':>7s} {'W_p5':>6s} {'repl':>5s} {'ruin%':>6s} {'beq_mn':>7s} {'beq_md':>7s}"
    print(hdr)
    print("-" * len(hdr))
    rows = {}
    for name, w in strategies.items():
        s = summarize(lc.evaluate(w, scenario))
        rows[name] = s
        print(f"{name:22s} {s['wealth_mean']:7.2f} {s['wealth_p5']:6.2f} "
              f"{s['repl_mean']:5.2f} {s['ruin_pct']:6.1f} {s['beq_mean']:7.2f} {s['beq_med']:7.2f}")
    print()
    print("Paper (optimal): W_mean 1.06  repl 1.24  ruin 6.7%  beq_mn 2.66  beq_md 0.96")
    print("Paper (TDF):     W_mean 0.77  repl 1.03  ruin 19.7% beq_mn 0.72  beq_md 0.27")
    print("(Our absolute levels run rosier per bootstrap long-horizon caveat;")
    print(" focus on the RANKING across strategies.)")
    print()

    print("=== B. All-equity ridge: dom weight 0->100%, intl = 1-dom ===")
    print(f"{'dom%':>5s} {'intl%':>6s} {'W_mean':>7s} {'W_p5':>6s} {'ruin%':>6s} {'beq_md':>7s}")
    best_ruin = (None, 1e9)
    best_p5 = (None, -1e9)
    for dom in np.arange(0.0, 1.0001, 0.05):
        w = lc.const_weights((dom, 1 - dom, 0, 0))
        s = summarize(lc.evaluate(w, scenario))
        print(f"{dom*100:5.0f} {(1-dom)*100:6.0f} {s['wealth_mean']:7.2f} "
              f"{s['wealth_p5']:6.2f} {s['ruin_pct']:6.1f} {s['beq_med']:7.2f}")
        if s["ruin_pct"] < best_ruin[1]:
            best_ruin = (dom, s["ruin_pct"])
        if s["wealth_p5"] > best_p5[1]:
            best_p5 = (dom, s["wealth_p5"])
    print()
    print(f"  Min ruin at dom={best_ruin[0]*100:.0f}% / intl={(1-best_ruin[0])*100:.0f}%  "
          f"(ruin {best_ruin[1]:.1f}%)")
    print(f"  Max 5th-pct wealth at dom={best_p5[0]*100:.0f}% / intl={(1-best_p5[0])*100:.0f}%  "
          f"(${best_p5[1]:.2f}M)")
    print()
    print("  Paper's optimum is ~33% dom / 67% intl. If our min-ruin / max-downside")
    print("  region sits in the intl-heavy half, the international-tilt finding replicates")
    print("  (the exact point needs the deferred utility/CE calc).")


if __name__ == "__main__":
    main()
