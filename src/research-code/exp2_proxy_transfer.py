"""Experiment 2: do proxies with different inductive biases agree with a bigger pretrained target?

The "target" stands in for the STDM: a larger patch transformer pretrained on reference-like
scenes with the camera offset hidden (real video without camera labels), then fine-tuned on a
synthetic design. Three proxies are trained on the same designs:

- mlp: an MLP from scratch (no weight sharing over positions);
- patch: a small patch transformer from scratch;
- patch_pre: the small patch transformer with the same kind of pretraining as the target.

Per model and design, gap = log(error trained on the design / error trained on the full design),
per reference item; the full design is the reference distribution here (no render-vs-photo gap).
Reported: each model's mean gap per design; agreement with the target across designs (set level)
and across items within a design (item level); and how well cheap scores computed from each
proxy's own features predict the *target's* item gaps.

uv run python src/research-code/exp2_proxy_transfer.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from exp1_predictors import designs, model_features  # noqa: E402
from facet_world import (DELTAS, K, ROOMS, STYLES, facet_counts, items, knn_margin,  # noqa: E402
                         make_appearance, new_proxy, pairs, render_slots, sample_scenes, train,
                         item_errors, view)

OUT = Path(__file__).parent / "results"
N_SYN, N_REF, N_PRE = 3000, 900, 8000
SEEDS = (0, 1)
FAR = [DELTAS.index(3), DELTAS.index(4)]

MODELS = {
    #             kind     width depth pre_steps ft_steps  ft_lr
    "mlp":       ("mlp",   1024, 2,    0,        5000,     1e-3),
    "patch":     ("patch", 128,  4,    0,        6000,     1e-3),
    "patch_pre": ("patch", 128,  4,    6000,     3000,     3e-4),
    "target":    ("patch", 256,  6,    10000,    5000,     3e-4),
}


def main():
    OUT.mkdir(exist_ok=True)
    app = make_appearance(0)
    rng = np.random.default_rng(10)
    ref = sample_scenes(rng, N_REF)
    rx, ry, _ = items(app, ref, rng)
    D = designs(np.random.default_rng(11))
    syn_sets = {n: sample_scenes(np.random.default_rng(300 + i), N_SYN, w) for i, (n, w) in enumerate(D.items())}
    pre_scenes = sample_scenes(np.random.default_rng(500), N_PRE)       # reference-like, all cells
    pre_data = pairs(app, pre_scenes, np.random.default_rng(501))

    errs = {m: {n: [] for n in D} for m in MODELS}
    feat_models = {}
    for m, (kind, width, depth, pre_steps, ft_steps, lr) in MODELS.items():
        for seed in SEEDS:
            init = None
            if pre_steps:
                base = new_proxy(1000 + seed, width, depth, kind)
                train(base, pre_data, pre_steps, seed=1000 + seed, hide_delta=True)
                init = {k: v.clone() for k, v in base.state_dict().items()}
                pre_err = item_errors(base, rx, ry).mean()
                print(f"{m} seed {seed}: pretrained, reference error before fine-tuning {pre_err:.4f}", flush=True)
            for n, syn in syn_sets.items():
                model = new_proxy(seed, width, depth, kind)
                if init is not None:
                    model.load_state_dict(init)
                train(model, pairs(app, syn, np.random.default_rng(seed)), ft_steps, seed=seed, lr=lr)
                errs[m][n].append(item_errors(model, rx, ry))
                if n == "full" and seed == 0:
                    feat_models[m] = model
                print(f"{m} seed {seed} {n}: {errs[m][n][-1].mean():.4f}", flush=True)

    gap, gap_far, mean_err = {}, {}, {}
    for m in MODELS:
        full = np.mean(errs[m]["full"], 0)
        gap[m] = {n: np.log(np.mean(errs[m][n], 0).mean(1) / full.mean(1)) for n in D}
        gap_far[m] = {n: np.log(np.mean(errs[m][n], 0)[:, FAR].mean(1) / full[:, FAR].mean(1)) for n in D}
        mean_err[m] = float(full.mean())

    names = [n for n in D if n != "full"]
    diner = (ref.room == ROOMS.index("restaurant")) & (ref.style == STYLES.index("retro"))
    table = {m: {n: round(float(gap[m][n].mean()), 3) for n in D} for m in MODELS}
    agree = {}
    for m in MODELS:
        if m == "target":
            continue
        set_rho = spearmanr([gap[m][n].mean() for n in names], [gap["target"][n].mean() for n in names])[0]
        item_rho = np.mean([spearmanr(gap[m][n], gap["target"][n])[0] for n in names])
        ratio = np.mean([gap[m][n].mean() for n in names]) / np.mean([gap["target"][n].mean() for n in names])
        agree[m] = {"set_level_spearman": float(set_rho), "item_level_spearman_mean": float(item_rho),
                    "gap_magnitude_vs_target": float(ratio)}

    # cheap scores against the target's gaps: generic facet counts vs each proxy's feature space
    cheap = {}
    for n in names:
        syn = syn_sets[n]
        cam = np.random.default_rng(400).integers(0, K, len(syn))
        sx = view(render_slots(app, syn), cam)
        counts = facet_counts(syn, ref)
        sc = {"cell_count": -np.log1p(counts["cell"]), "min_facet_pair": -np.log1p(counts["min_pair"])}
        for m, model in feat_models.items():
            sc[f"{m}_feature_knn"] = knn_margin(model_features(model, rx), model_features(model, sx))
        for k, v in sc.items():
            cheap.setdefault(k, []).append(spearmanr(v, gap["target"][n])[0] if np.std(v) > 0 else np.nan)
    cheap = {k: {"item_level_spearman_vs_target_mean": float(np.nanmean(v)), "per_design": dict(zip(names, map(float, v)))}
             for k, v in cheap.items()}

    result = {
        "mean_gap": table,
        "mean_gap_far": {m: {n: round(float(gap_far[m][n].mean()), 3) for n in D} for m in MODELS},
        "full_design_error": mean_err,
        "agreement_with_target": agree,
        "diner_gap": {m: {n: round(float(gap[m][n][diner].mean()), 3) for n in
                          ("no_diner", "living+restaurant", "living+bathroom", "no_restaurant")} for m in MODELS},
        "cheap_scores_vs_target": cheap,
        "settings": {"models": MODELS, "seeds": list(SEEDS), "n_syn": N_SYN, "n_pre": N_PRE},
    }
    (OUT / "exp2_proxy_transfer.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(OUT / "exp2_gaps.npz", **{f"{m}__{n}": gap[m][n] for m in MODELS for n in D})
    print(json.dumps({k: result[k] for k in ("mean_gap", "full_design_error", "agreement_with_target", "diner_gap")}, indent=1))
    print(json.dumps({k: v["item_level_spearman_vs_target_mean"] for k, v in cheap.items()}, indent=1))


if __name__ == "__main__":
    main()
