"""Stationary (country-)block bootstrap over the 16 country panels.

One simulated lifetime is a sequence of `horizon` annual 4-asset real-return
vectors, built by:
  1. pick a home country uniformly at random;
  2. pick a random start year within that country's panel;
  3. copy consecutive years (circular wrap) for a geometrically distributed
     block length (mean 10 years, p=0.1);
  4. if more years are needed, pick a NEW random country + start year and draw
     another block; repeat until `horizon` years are filled.

All four assets are copied together from each drawn country-year, preserving
cross-asset dependence. Blocks stay within one country, preserving the joint
currency/inflation lens. Block boundaries cross countries, generating variety.

This module exposes `bootstrap_paths(...)` for downstream use and runs a
validation suite when executed directly:
  - 1-year marginal moments (bootstrap vs pooled sample)
  - cross-asset correlations (bootstrap vs pooled sample)
  - 30-year compounded-return distribution (bootstrap vs actual rolling windows)
    <- the load-bearing long-horizon check
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(r"E:\Portfolio-split\data")
ASSETS = ["dom_eq_real", "intl_eq_real", "bond_real", "bill_real"]
MEAN_BLOCK = 10  # years
P_BLOCK = 1.0 / MEAN_BLOCK


def load_country_arrays() -> dict[str, np.ndarray]:
    """Return {country: (n_years, 4) array of real returns}, year-sorted."""
    df = pd.read_parquet(DATA / "country_panels.parquet")
    out = {}
    for c, g in df.sort_values(["home_country", "year"]).groupby("home_country"):
        out[c] = g[ASSETS].to_numpy()
    return out


def bootstrap_paths(arrays: dict[str, np.ndarray], n_paths: int, horizon: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Return array (n_paths, horizon, 4) of bootstrapped real returns.

    Stationary block bootstrap with country-restricted blocks and circular wrap.
    Vectorized across paths one filled-year at a time for speed.
    """
    countries = list(arrays.keys())
    lengths = np.array([a.shape[0] for a in countries_lengths(arrays)])
    # Pre-stack for fast index: list of arrays, parallel length list.
    arrs = [arrays[c] for c in countries]
    n_country = len(countries)

    out = np.empty((n_paths, horizon, 4), dtype=np.float64)
    # State per path: which country we're drawing from, and the current row.
    cur_country = rng.integers(0, n_country, size=n_paths)
    cur_row = np.array([rng.integers(0, lengths[k]) for k in cur_country])

    for t in range(horizon):
        # Emit current observation for every path.
        for k in range(n_country):
            mask = cur_country == k
            if mask.any():
                rows = cur_row[mask] % lengths[k]
                out[mask, t, :] = arrs[k][rows, :]
        # Decide whether each path starts a NEW block next step.
        new_block = rng.random(n_paths) < P_BLOCK
        # Paths continuing: advance row by 1 (wrap handled at read time).
        cur_row = cur_row + 1
        # Paths starting a new block: fresh country + fresh start row.
        n_new = int(new_block.sum())
        if n_new:
            new_c = rng.integers(0, n_country, size=n_new)
            cur_country[new_block] = new_c
            cur_row[new_block] = [rng.integers(0, lengths[k]) for k in new_c]
    return out


def countries_lengths(arrays: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Helper: list of per-country arrays in dict order (keeps order stable)."""
    return list(arrays.values())


def pooled_sample(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return np.vstack(list(arrays.values()))


def rolling_compounded(arrays: dict[str, np.ndarray], horizon: int) -> dict[str, np.ndarray]:
    """Actual within-country rolling `horizon`-year compounded gross returns."""
    out = {a: [] for a in ASSETS}
    for arr in arrays.values():
        n = arr.shape[0]
        if n < horizon:
            continue
        for s in range(n - horizon + 1):
            window = arr[s:s + horizon, :]
            comp = np.prod(1 + window, axis=0) - 1
            for j, a in enumerate(ASSETS):
                out[a].append(comp[j])
    return {a: np.array(v) for a, v in out.items()}


def main() -> None:
    rng = np.random.default_rng(20260528)
    arrays = load_country_arrays()
    print(f"Loaded {len(arrays)} country panels.")
    print(f"Block: geometric mean {MEAN_BLOCK}y (p={P_BLOCK}).  Circular wrap within country.")
    print()

    # --- Validation 1: 1-year marginal moments ---
    n_paths, horizon = 200_000, 65
    paths = bootstrap_paths(arrays, n_paths=n_paths, horizon=horizon, rng=rng)
    boot_year1 = paths.reshape(-1, 4)  # all simulated annual returns
    sample = pooled_sample(arrays)

    print("=== Validation 1: 1-year marginal moments (real returns) ===")
    print(f"{'asset':14s} {'boot_mean':>10s} {'samp_mean':>10s} {'boot_sd':>9s} {'samp_sd':>9s}")
    for j, a in enumerate(ASSETS):
        bm, sm = boot_year1[:, j].mean(), sample[:, j].mean()
        bsd, ssd = boot_year1[:, j].std(), sample[:, j].std()
        print(f"{a:14s} {bm*100:9.2f}% {sm*100:9.2f}% {bsd*100:8.2f}% {ssd*100:8.2f}%")
    print("  (Bootstrap marginals should match pooled sample within MC noise.)")
    print()

    # --- Validation 2: cross-asset correlations ---
    print("=== Validation 2: cross-asset correlation (bootstrap vs sample) ===")
    bc = np.corrcoef(boot_year1.T)
    sc = np.corrcoef(sample.T)
    print("Bootstrap:")
    print(pd.DataFrame(bc, index=ASSETS, columns=ASSETS).round(3).to_string())
    print("Sample:")
    print(pd.DataFrame(sc, index=ASSETS, columns=ASSETS).round(3).to_string())
    print("  (Within-block copying of all 4 assets should preserve these.)")
    print()

    # --- Validation 3: 30-year compounded distribution (THE key check) ---
    H = 30
    paths30 = bootstrap_paths(arrays, n_paths=200_000, horizon=H, rng=rng)
    boot_comp = np.prod(1 + paths30, axis=1) - 1  # (n_paths, 4)
    actual = rolling_compounded(arrays, H)

    print(f"=== Validation 3: {H}-year compounded real return distribution ===")
    print("Bootstrap should reproduce the actual rolling-window distribution if")
    print("long-horizon (decade-scale) dependence is preserved.")
    print()
    pctiles = [5, 25, 50, 75, 95]
    for j, a in enumerate(ASSETS):
        b = boot_comp[:, j]
        s = actual[a]
        print(f"  {a}:")
        print(f"    {'pctile':>8s} {'bootstrap':>12s} {'actual_roll':>12s}")
        for p in pctiles:
            print(f"    {p:7d}% {np.percentile(b,p)*100:11.1f}% {np.percentile(s,p)*100:11.1f}%")
        print(f"    {'mean':>8s} {b.mean()*100:11.1f}% {s.mean()*100:11.1f}%   (actual n={len(s)})")
        print()


if __name__ == "__main__":
    main()
