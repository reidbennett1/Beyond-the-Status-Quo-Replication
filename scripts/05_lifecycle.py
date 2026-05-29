"""Lifecycle simulation engine -> four outcome metrics per simulated couple.

Reproduces the paper's Table IV / Figure 5 outcome measures (NOT the welfare /
certainty-equivalent calc, which is deferred to a later script that needs
utility-function calibration):
  - wealth at retirement (real $)
  - income replacement rate
  - financial ruin (wealth hits 0 before both spouses die)
  - bequest (real wealth at death of last survivor)

Frozen spec (see project memory):
  - couple, both age 25 at t=0; one male, one female mortality
  - flat real household income $60k, ages 25-64 (40 working years)
  - save 10% of income each working year
  - 4% rule: constant real withdrawal = 4% of wealth at retirement
  - flat real Social Security: $30k/yr while both alive, $18k/yr when one alive,
    starting at age 65
  - mortality: Gompertz, calibrated to SSA-like e(65); identical across strategies
  - returns: annual real, from the country-block bootstrap (script 04)

A "strategy" is a function age -> 4-vector of weights (dom_eq, intl_eq, bond, bill)
summing to 1. Weights are applied each year; the bootstrap supplies that year's
4 asset real returns.
"""

from pathlib import Path
import numpy as np

import importlib.util
SPEC = importlib.util.spec_from_file_location(
    "bootstrap04", str(Path(r"E:\Portfolio-split\scripts\04_bootstrap.py")))
boot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(boot)

# ---- Frozen parameters ----
AGE_START = 25
AGE_RET = 65
AGE_MAX = 110          # hard cap; mortality makes reaching this ~impossible
WORK_YEARS = AGE_RET - AGE_START      # 40
MAX_YEARS = AGE_MAX - AGE_START       # 85
INCOME = 60_000.0
SAVE_RATE = 0.10
WITHDRAW_RATE = 0.04
SS_COUPLE = 30_000.0
SS_SINGLE = 18_000.0

# Gompertz mortality: mu(x) = (1/beta) * exp((x - M) / beta); q_x = 1 - exp(-int).
# Mode M is solved (below) so that e(65) matches SSA-like targets:
#   male ~17 yrs, female ~20 yrs. beta (dispersion) fixed at 11.
GOMP_BETA_MALE = 11.0
GOMP_BETA_FEMALE = 11.0
TARGET_E65_MALE = 17.0
TARGET_E65_FEMALE = 20.0


def gompertz_qx(age: np.ndarray, M: float, beta: float) -> np.ndarray:
    """One-year death probability at integer age x (integrate hazard x->x+1)."""
    # Integral of mu from x to x+1 = exp((x-M)/beta) * (exp(1/beta) - 1).
    integ = np.exp((age - M) / beta) * (np.exp(1.0 / beta) - 1.0)
    return 1.0 - np.exp(-integ)


def life_expectancy(M: float, beta: float, from_age: int = 65) -> float:
    """E[remaining years | alive at from_age], discrete annual survival."""
    ages = np.arange(from_age, 121)
    q = gompertz_qx(ages, M, beta)
    surv = np.cumprod(1 - q)  # prob alive at end of each year given alive at from_age
    return surv.sum()  # sum of survival probs ~ expected remaining years


def solve_mode(target_e65: float, beta: float) -> float:
    """Bisection on Gompertz mode M so that e(65) == target_e65."""
    lo, hi = 60.0, 110.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if life_expectancy(mid, beta, 65) < target_e65:
            lo = mid  # need later mortality -> larger M
        else:
            hi = mid
    return 0.5 * (lo + hi)


GOMP_M_MALE = solve_mode(TARGET_E65_MALE, GOMP_BETA_MALE)
GOMP_M_FEMALE = solve_mode(TARGET_E65_FEMALE, GOMP_BETA_FEMALE)


def draw_death_ages(n: int, M: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Draw age at death for n individuals (from birth-age 25 onward)."""
    ages = np.arange(AGE_START, AGE_MAX + 1)
    q = gompertz_qx(ages, M, beta)
    q[-1] = 1.0  # force death by AGE_MAX
    # Survival curve from AGE_START.
    surv = np.concatenate([[1.0], np.cumprod(1 - q)[:-1]])
    death_prob = surv * q  # prob of dying exactly in year of each age
    death_prob = death_prob / death_prob.sum()
    return rng.choice(ages, size=n, p=death_prob)


def draw_scenario(n_paths: int, rng: np.random.Generator):
    """Draw the shared scenario set: bootstrapped returns + mortality.

    Returned once and reused across all strategies (common random numbers), so
    differences between strategies reflect the strategies, not MC noise.
    """
    arrays = boot.load_country_arrays()
    returns = boot.bootstrap_paths(arrays, n_paths=n_paths, horizon=MAX_YEARS, rng=rng)
    death_m = draw_death_ages(n_paths, GOMP_M_MALE, GOMP_BETA_MALE, rng)
    death_f = draw_death_ages(n_paths, GOMP_M_FEMALE, GOMP_BETA_FEMALE, rng)
    return returns, death_m, death_f


def evaluate(strategy_weights: np.ndarray, scenario):
    """Evaluate one strategy on a pre-drawn scenario set.

    strategy_weights: (MAX_YEARS, 4) array of weights by year-of-life index.
    scenario: (returns, death_m, death_f) from draw_scenario().
    Returns dict of per-path arrays.
    """
    returns, death_m, death_f = scenario
    n_paths = returns.shape[0]

    # Portfolio real return each year = sum_w(weights * asset returns).
    port_ret = np.einsum("nya,ya->ny", returns, strategy_weights)  # (n, 85)
    last_death_age = np.maximum(death_m, death_f)

    wealth = np.zeros(n_paths)
    # ---- Accumulation: ages 25..64 ----
    annual_save = INCOME * SAVE_RATE
    for y in range(WORK_YEARS):
        # grow then contribute at year end
        wealth = wealth * (1 + port_ret[:, y]) + annual_save
    wealth_at_ret = wealth.copy()

    # ---- Retirement: ages 65.. ----
    withdrawal = WITHDRAW_RATE * wealth_at_ret  # constant real $ (4% rule)
    ruined = np.zeros(n_paths, dtype=bool)
    consumption_sum = np.zeros(n_paths)   # sum of real consumption over retirement
    consumption_years = np.zeros(n_paths)

    for y in range(WORK_YEARS, MAX_YEARS):
        age = AGE_START + y
        alive_m = death_m > age          # alive at start of this retirement year
        alive_f = death_f > age
        n_alive = alive_m.astype(int) + alive_f.astype(int)
        active = n_alive > 0
        if not active.any():
            break
        # grow portfolio
        wealth = np.where(active, wealth * (1 + port_ret[:, y]), wealth)
        # withdraw (only if still solvent and alive)
        can_draw = active & (wealth > 0)
        draw = np.where(can_draw, np.minimum(withdrawal, wealth), 0.0)
        wealth = wealth - draw
        # ruin flag: alive but wealth depleted to 0 and tried to draw full amount
        newly_ruined = active & (wealth <= 0) & (~ruined)
        ruined = ruined | (newly_ruined & (draw < withdrawal - 1e-9))
        # Social Security by household size
        ss = np.where(n_alive == 2, SS_COUPLE, np.where(n_alive == 1, SS_SINGLE, 0.0))
        cons = draw + ss
        consumption_sum += np.where(active, cons, 0.0)
        consumption_years += active.astype(int)

    # bequest = wealth remaining at last death (0 if ruined)
    bequest = np.where(wealth > 0, wealth, 0.0)
    # mean real consumption per retirement year
    mean_cons = np.where(consumption_years > 0, consumption_sum / np.maximum(consumption_years, 1), 0.0)
    replacement = mean_cons / INCOME

    return {
        "wealth_at_ret": wealth_at_ret,
        "replacement": replacement,
        "ruined": ruined,
        "bequest": bequest,
        "last_death_age": last_death_age,
    }


def const_weights(w: tuple) -> np.ndarray:
    """Age-invariant strategy: same weights every year."""
    return np.tile(np.array(w, dtype=float), (MAX_YEARS, 1))


def main():
    print("=== Mortality calibration check (Gompertz) ===")
    em = life_expectancy(GOMP_M_MALE, GOMP_BETA_MALE, 65)
    ef = life_expectancy(GOMP_M_FEMALE, GOMP_BETA_FEMALE, 65)
    print(f"  e(65) male   = {em:.1f} yrs  -> age {65+em:.1f}   (SSA ~17y / age 82)")
    print(f"  e(65) female = {ef:.1f} yrs  -> age {65+ef:.1f}   (SSA ~20y / age 85)")
    print()

    rng = np.random.default_rng(20260528)
    # Sanity run on the headline strategy 33/67 all-equity.
    w = const_weights((0.33, 0.67, 0.0, 0.0))
    scenario = draw_scenario(n_paths=200_000, rng=rng)
    res = evaluate(w, scenario)

    print("=== Sanity run: 33% dom / 67% intl, all equity, 200k couples ===")
    W = res["wealth_at_ret"]
    print(f"  Wealth at retirement:  mean ${W.mean()/1e6:.2f}M   median ${np.median(W)/1e6:.2f}M   "
          f"5th ${np.percentile(W,5)/1e6:.2f}M")
    print(f"  Replacement rate:      mean {res['replacement'].mean():.2f}   "
          f"median {np.median(res['replacement']):.2f}")
    print(f"  Ruin probability:      {res['ruined'].mean()*100:.1f}%")
    B = res["bequest"]
    print(f"  Bequest:               mean ${B.mean()/1e6:.2f}M   median ${np.median(B)/1e6:.2f}M")
    print(f"  Mean age at last death: {res['last_death_age'].mean():.1f}")
    print()
    print("  (Sanity ranges: replacement near ~1, ruin single digits for all-equity,")
    print("   bequest right-skewed. Absolute levels approximate per bootstrap caveat.)")


if __name__ == "__main__":
    main()
