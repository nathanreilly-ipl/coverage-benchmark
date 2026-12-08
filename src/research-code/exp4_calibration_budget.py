"""Experiment 4: how many STDM evaluations does it take to trust a proxy?

No training: statistics of the proxy -> STDM link. Candidate synthetic sets get a proxy score and,
for a few of them, an STDM score. With a true correlation rho between the two (over candidate
sets), this computes:

- the 95% interval on the measured correlation from n STDM evaluations (Fisher z), and on the
  Spearman correlation by simulation;
- pairwise decision accuracy: the chance the proxy orders two candidate sets as the STDM would,
  1/2 + arcsin(rho)/pi for Gaussian scores (Kendall's tau = 2 arcsin(rho)/pi);
- attenuation by seed noise: with reliabilities r_p and r_s (the share of between-set variance
  that is not seed noise), the correlation one measures is rho * sqrt(r_p * r_s);
- the number of STDM evaluations needed to show rho > 0, or rho > 0.5, at 80% power.

uv run python src/research-code/exp4_calibration_budget.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr

OUT = Path(__file__).parent / "results"


def fisher_ci(r, n):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def n_for_power(rho, rho0=0.0, power=0.8, alpha=0.05):
    """One-sided test of rho > rho0 via Fisher z."""
    dz = np.arctanh(rho) - np.arctanh(rho0)
    if dz <= 0:
        return None
    return int(np.ceil(((norm.ppf(1 - alpha) + norm.ppf(power)) / dz) ** 2 + 3))


def sim_spearman_interval(rho, n, reps=20000, seed=0):
    rng = np.random.default_rng(seed)
    cov = [[1, rho], [rho, 1]]
    out = np.empty(reps)
    for i in range(reps):
        x = rng.multivariate_normal([0, 0], cov, size=n)
        out[i] = spearmanr(x[:, 0], x[:, 1])[0]
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975)), float((out > 0).mean())


def main():
    OUT.mkdir(exist_ok=True)
    rhos = (0.5, 0.7, 0.8, 0.9)
    ns = (5, 8, 12, 20, 40)
    res = {"pairwise_accuracy": {str(r): float(0.5 + np.arcsin(r) / np.pi) for r in rhos},
           "fisher_ci": {}, "spearman_sim": {}, "n_for_power": {}, "attenuation": {}}
    for r in rhos:
        res["fisher_ci"][str(r)] = {str(n): fisher_ci(r, n) for n in ns}
        res["spearman_sim"][str(r)] = {str(n): sim_spearman_interval(r, n, reps=4000) for n in ns}
        res["n_for_power"][str(r)] = {"rho>0": n_for_power(r, 0.0), "rho>0.5": n_for_power(r, 0.5)}
    for rel in (1.0, 0.8, 0.5, 0.3):
        res["attenuation"][str(rel)] = {str(r): float(r * np.sqrt(rel * rel)) for r in rhos}
    (OUT / "exp4_calibration_budget.json").write_text(json.dumps(res, indent=2))

    print("pairwise accuracy:", {k: round(v, 3) for k, v in res["pairwise_accuracy"].items()})
    print("\nSpearman 95% interval by simulation (rho, n): lo, hi, share > 0")
    for r in rhos:
        print(r, {n: tuple(round(x, 2) for x in v) for n, v in res["spearman_sim"][str(r)].items()})
    print("\nn for 80% power:", res["n_for_power"])
    print("\nmeasured rho when both sides have reliability rel:", res["attenuation"])


if __name__ == "__main__":
    main()
