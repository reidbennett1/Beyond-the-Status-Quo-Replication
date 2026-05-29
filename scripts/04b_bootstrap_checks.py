"""Two discriminating checks on the bootstrap before building the lifecycle model.

Check 1 (bug-catcher): boot-vs-actual mean compounded return at horizons
  1, 5, 10, 20, 30. Expected ~0 relative gap at H<=10 (within block length),
  growing beyond. A large gap at H=5 would indicate a mechanical bug.

Check 2 (isolate cross-country splicing): USA-only bootstrap vs USA actual
  rolling 30y. Removing cross-country splicing should tighten the match,
  showing that the pooled divergence is the intended scenario diversity.
"""

from pathlib import Path
import numpy as np

# Reuse functions from 04_bootstrap.py by direct import via path.
import importlib.util
SPEC = importlib.util.spec_from_file_location(
    "bootstrap04", str(Path(r"E:\Portfolio-split\scripts\04_bootstrap.py")))
boot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(boot)

ASSETS = boot.ASSETS


def mean_compounded_boot(arrays, horizon, rng, n_paths=100_000):
    paths = boot.bootstrap_paths(arrays, n_paths=n_paths, horizon=horizon, rng=rng)
    comp = np.prod(1 + paths, axis=1) - 1
    return comp.mean(axis=0)


def mean_compounded_actual(arrays, horizon):
    roll = boot.rolling_compounded(arrays, horizon)
    return np.array([roll[a].mean() for a in ASSETS])


def main():
    rng = np.random.default_rng(7)
    arrays = boot.load_country_arrays()

    print("=== Check 1: boot-vs-actual mean compounded return across horizons ===")
    print("Relative gap = (boot - actual) / (1 + actual).  Expect ~0 at H<=10.")
    print()
    horizons = [1, 5, 10, 20, 30]
    header = f"{'asset':14s}" + "".join(f"{f'H={h}':>12s}" for h in horizons)
    print(header)
    for j, a in enumerate(ASSETS):
        row = f"{a:14s}"
        for h in horizons:
            b = mean_compounded_boot(arrays, h, rng)[j]
            s = mean_compounded_actual(arrays, h)[j]
            rel = (b - s) / (1 + s)
            row += f"{rel*100:11.1f}%"
        print(row)
    print()
    print("  Reading: small at H=1,5,10; growing at H=20,30 = mean-reversion")
    print("  breaking (expected). A spike at H=5 would signal a bug.")
    print()

    # --- Check 2: USA-only bootstrap vs USA rolling ---
    print("=== Check 2: USA-only bootstrap vs USA actual rolling 30y ===")
    usa_only = {"USA": arrays["USA"]}
    H = 30
    paths = boot.bootstrap_paths(usa_only, n_paths=100_000, horizon=H, rng=rng)
    boot_comp = np.prod(1 + paths, axis=1) - 1
    actual = boot.rolling_compounded(usa_only, H)

    pctiles = [5, 25, 50, 75, 95]
    for j, a in enumerate(ASSETS):
        b = boot_comp[:, j]
        s = actual[a]
        print(f"  {a}:")
        print(f"    {'pctile':>8s} {'USA_boot':>12s} {'USA_actual':>12s}")
        for p in pctiles:
            print(f"    {p:7d}% {np.percentile(b,p)*100:11.1f}% {np.percentile(s,p)*100:11.1f}%")
        print(f"    {'mean':>8s} {b.mean()*100:11.1f}% {s.mean()*100:11.1f}%   (actual n={len(s)})")
        print()
    print("  If USA-only matches its own rolling windows much better than the")
    print("  pooled 16-country test did, the pooled divergence is cross-country")
    print("  scenario diversity (path B earning its keep), not a bug.")


if __name__ == "__main__":
    main()
