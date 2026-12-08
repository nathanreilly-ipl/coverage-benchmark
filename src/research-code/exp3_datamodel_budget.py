"""Experiment 3: how many proxy trainings does a group-level datamodel need?

Groups: the 15 (room, style) cells, lighting uniform within each. One proxy run trains on a fixed
budget of N scenes spread evenly over a random half of the groups, and is scored per reference
group (mean log error of its items). Fitted from M runs, three surrogates predict held-out runs:

- linear datamodel (Ilyas et al. 2022) per reference group: 16 coefficients each, ridge;
- facet-structured model shared by all reference groups: intercept per reference group plus a few
  shared terms (own group present, share of the group's room type present, share of its style
  present, number of groups present), the regression a facet design implies;
- leave-one-group-out ablations (16 runs): each removal's effect, added up.

Also measures seed noise against the spread between subsets, which sets how many runs a real
proxy needs, and checks whether the facet model's coefficients are stable at small M.

uv run python src/research-code/exp3_datamodel_budget.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV, LinearRegression

sys.path.insert(0, str(Path(__file__).parent))
from facet_world import CELLS, LIGHTS, ROOMS, STYLES, fit_and_score, items, make_appearance, sample_scenes  # noqa: E402

OUT = Path(__file__).parent / "results"
N_SYN, N_REF, STEPS = 2000, 900, 3000
GROUPS = list(itertools.product(range(len(ROOMS)), range(len(STYLES))))
G = len(GROUPS)
M_TRAIN, M_TEST = 160, 40
BUDGETS = (8, 16, 32, 64, 160)
NOISE_SUBSETS, NOISE_SEEDS = 10, 3


def weights_for(z: np.ndarray) -> np.ndarray:
    """Cell weights giving the included groups equal shares."""
    w = np.zeros(len(CELLS))
    for i, (r, s, l) in enumerate(CELLS):
        w[i] = z[GROUPS.index((r, s))]
    return w


def facet_design(Z: np.ndarray) -> np.ndarray:
    """Stacked rows (run, reference group) -> [one-hot reference group | shared facet terms]."""
    rows = []
    for z in Z:
        for c, (r, s) in enumerate(GROUPS):
            same_room = np.mean([z[GROUPS.index((r, t))] for t in range(len(STYLES))])
            same_style = np.mean([z[GROUPS.index((q, s))] for q in range(len(ROOMS))])
            oh = np.zeros(G)
            oh[c] = 1
            rows.append(np.concatenate([oh, [z[c], same_room, same_style, z.sum() / G]]))
    return np.array(rows)


def main():
    OUT.mkdir(exist_ok=True)
    app = make_appearance(0)
    rng = np.random.default_rng(10)
    ref = sample_scenes(rng, N_REF)
    rx, ry, _ = items(app, ref, rng)
    ref_group = np.array([GROUPS.index((r, s)) for r, s in zip(ref.room, ref.style)])

    def run(z: np.ndarray, seed: int) -> np.ndarray:
        syn = sample_scenes(np.random.default_rng(10_000 + seed * 7919 + int(z @ (2 ** np.arange(G)))), N_SYN, weights_for(z))
        e, _ = fit_and_score(app, syn, rx, ry, seed=seed, steps=STEPS)
        le = np.log(e.mean(1))
        return np.array([le[ref_group == c].mean() for c in range(G)])

    zr = np.random.default_rng(20)
    Z = []
    while len(Z) < M_TRAIN + M_TEST:
        z = (zr.random(G) < 0.5).astype(float)
        if z.sum() >= 3:
            Z.append(z)
    Z = np.array(Z)
    Y = np.array([run(z, seed=i) for i, z in enumerate(Z)])
    print("random subsets done", flush=True)
    Ztr, Ytr, Zte, Yte = Z[:M_TRAIN], Y[:M_TRAIN], Z[M_TRAIN:], Y[M_TRAIN:]

    # seed noise: the same subsets with other seeds
    noise = np.array([[run(Z[i], seed=1000 + j) for j in range(NOISE_SEEDS - 1)] for i in range(NOISE_SUBSETS)])
    within = np.concatenate([Y[:NOISE_SUBSETS, None], noise], 1)           # (subsets, seeds, G)
    seed_var = within.var(1, ddof=1).mean(0)                              # per reference group
    between_var = Y.var(0, ddof=1)
    print("seed noise done", flush=True)

    # leave-one-group-out
    full = np.ones(G)
    y_full = np.mean([run(full, seed=2000 + j) for j in range(2)], 0)
    loo = np.array([run(np.where(np.arange(G) == g, 0.0, 1.0), seed=3000 + g) for g in range(G)])
    effect = loo - y_full                                                  # (removed group, reference group)
    pred_loo = np.array([y_full + effect[z == 0].sum(0) for z in Zte])
    print("leave-one-out done", flush=True)

    def score(pred):
        """Mean over reference groups of the correlation across held-out runs, and the RMSE."""
        r = np.mean([np.corrcoef(pred[:, c], Yte[:, c])[0, 1] for c in range(G)])
        return float(r), float(np.sqrt(np.mean((pred - Yte) ** 2)))

    out = {"loo_additive_16_runs": dict(zip(("r", "rmse"), score(pred_loo)))}
    # the noise ceiling: how well a perfect predictor of the expected value could correlate
    reliability = 1 - seed_var / between_var
    out["noise"] = {
        "seed_sd_mean": float(np.sqrt(seed_var).mean()),
        "between_subset_sd_mean": float(np.sqrt(between_var).mean()),
        "reliability_mean": float(reliability.mean()),
        "max_attainable_r": float(np.sqrt(reliability.clip(0)).mean()),
    }
    reps = 20
    for M in BUDGETS:
        lin, fac = [], []
        coefs = []
        for rep in range(reps if M < M_TRAIN else 1):
            idx = np.random.default_rng(rep).choice(M_TRAIN, M, replace=False) if M < M_TRAIN else np.arange(M_TRAIN)
            dm = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Ztr[idx], Ytr[idx])
            lin.append(score(dm.predict(Zte)))
            fm = LinearRegression(fit_intercept=False).fit(facet_design(Ztr[idx]), Ytr[idx].ravel())
            fac.append(score(fm.predict(facet_design(Zte)).reshape(len(Zte), G)))
            coefs.append(fm.coef_[G:])
        out[f"M={M}"] = {
            "linear_datamodel": dict(zip(("r", "rmse"), np.mean(lin, 0).tolist())),
            "facet_model": dict(zip(("r", "rmse"), np.mean(fac, 0).tolist())),
            "facet_coef_mean": np.mean(coefs, 0).round(3).tolist(),
            "facet_coef_sd": np.std(coefs, 0).round(3).tolist(),
        }
        print(M, out[f"M={M}"], flush=True)
    out["facet_coef_names"] = ["own_group", "share_same_room", "share_same_style", "share_groups_present"]
    out["settings"] = {"n_syn": N_SYN, "steps": STEPS, "groups": G, "m_train": M_TRAIN, "m_test": M_TEST}
    (OUT / "exp3_datamodel_budget.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(OUT / "exp3_runs.npz", Z=Z, Y=Y, noise=noise, loo=loo, y_full=y_full)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
