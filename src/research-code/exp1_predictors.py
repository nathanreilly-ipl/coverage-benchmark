"""Experiment 1: which cheap coverage score tracks the coverage gap a retrained proxy measures?

Ground truth, per reference item and synthetic-set design: gap = log(error of a proxy trained on
the design / error of a proxy trained on the reference distribution), averaged over seeds and
over offsets (and over far offsets 3-4 alone). Positive means the design leaves the item worse off.

Cheap scores, each signed so that higher means "less covered":
- appearance k-NN margin: pixel PCA, which weights lighting and colour heavily (stands in for
  DINOv2 without adaptation);
- content k-NN margin: bag of visible objects, appearance-blind (stands in for a caption space);
- room count: how many training scenes share the item's room type (a category tree's unit);
- facet counts: the rarest of the item's facets alone, of its facet pairs, its exact cell;
- model-feature k-NN margin: the penultimate activations of a proxy trained on all the synthetic
  data available (one training, then reused for every design);
- gradient k-NN margin: LESS-style projected last-layer gradients at a short warm-up checkpoint.

Also: the user's diner question, restaurant + living room vs bathroom + living room.

uv run python src/research-code/exp1_predictors.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from facet_world import (CELLS, DELTAS, DEV, LIGHTS, OBJECTS, ROOMS, STYLES, VIEW, K,  # noqa: E402
                         facet_counts, fit_and_score, items, knn_margin, make_appearance, new_proxy,
                         pairs, render_slots, sample_scenes, train, view)

OUT = Path(__file__).parent / "results"
N_SYN = 3000
N_REF = 900
SEEDS = (0, 1, 2)
STEPS = 5000
FAR = [DELTAS.index(3), DELTAS.index(4)]


def cell_mask(pred) -> np.ndarray:
    return np.array([1.0 if pred(ROOMS[r], STYLES[s], LIGHTS[l]) else 0.0 for r, s, l in CELLS])


def designs(rng) -> dict[str, np.ndarray]:
    rand = np.zeros(len(CELLS))
    rand[rng.choice(len(CELLS), len(CELLS) // 2, replace=False)] = 1
    return {
        "full": cell_mask(lambda r, s, l: True),
        "no_diner": cell_mask(lambda r, s, l: not (r == "restaurant" and s == "retro")),
        "no_restaurant": cell_mask(lambda r, s, l: r != "restaurant"),
        "no_retro": cell_mask(lambda r, s, l: s != "retro"),
        "no_dim": cell_mask(lambda r, s, l: l != "dim"),
        # every facet pair present, a third of the cells: light = (room + style) mod 3
        "pairs_only": cell_mask(lambda r, s, l: LIGHTS.index(l) == (ROOMS.index(r) + STYLES.index(s)) % 3),
        "random_half": rand,
        # the diner question: two room types each, retro present, no diner
        "living+restaurant": cell_mask(lambda r, s, l: r in ("living", "restaurant")
                                       and not (r == "restaurant" and s == "retro")),
        "living+bathroom": cell_mask(lambda r, s, l: r in ("living", "bathroom")),
    }


def bag_of_objects(scenes, cam) -> np.ndarray:
    idx = (cam[:, None] + np.arange(VIEW)[None, :]) % K
    vis = scenes.slots[np.arange(len(scenes))[:, None], idx]
    bag = np.zeros((len(scenes), len(OBJECTS)))
    np.add.at(bag, (np.repeat(np.arange(len(scenes)), VIEW), vis.ravel()), 1)
    return bag


@torch.no_grad()
def model_features(model, x) -> np.ndarray:
    xt = torch.as_tensor(x, device=DEV)
    f = [model.features(xt, torch.full((len(x),), j, device=DEV, dtype=torch.long)) for j in range(len(DELTAS))]
    return torch.cat(f, 1).cpu().numpy()


def grad_features(model, x, y, proj_r, proj_h) -> np.ndarray:
    """Per item, the last layer's loss gradient summed over offsets, Kronecker-projected:
    sum_d (A r_d)(B h_d)^T, flattened. Inner products approximate the full last-layer ones."""
    xt = torch.as_tensor(x, device=DEV)
    out = 0
    with torch.no_grad():
        for j in range(len(DELTAS)):
            d = torch.full((len(x),), j, device=DEV, dtype=torch.long)
            h = model.features(xt, d)
            r = model.head(h) - torch.as_tensor(y[:, j], device=DEV)
            out = out + torch.einsum("na,nb->nab", r @ proj_r.T, h @ proj_h.T)
    return out.reshape(len(x), -1).cpu().numpy()


def main():
    OUT.mkdir(exist_ok=True)
    app = make_appearance(0)
    rng = np.random.default_rng(10)
    ref = sample_scenes(rng, N_REF)
    rx, ry, rcam = items(app, ref, rng)
    D = designs(np.random.default_rng(11))

    # one input view per synthetic scene, as a render set would give
    def syn_rows(s, seed):
        r = np.random.default_rng(seed)
        cam = r.integers(0, K, len(s))
        return view(render_slots(app, s), cam), bag_of_objects(s, cam), cam

    # appearance space: PCA of pixels on a broad, separate photo set
    broad = sample_scenes(np.random.default_rng(12), 5000)
    bx, _, _ = syn_rows(broad, 13)
    pca = PCA(32, random_state=0).fit(bx)

    # the reference distribution's proxy (oracle) per seed
    oracle = []
    for seed in SEEDS:
        tr = sample_scenes(np.random.default_rng(100 + seed), N_SYN)
        e, _ = fit_and_score(app, tr, rx, ry, seed=seed, steps=STEPS)
        oracle.append(e)
    oracle = np.mean(oracle, 0)

    # model-aware spaces from the whole synthetic pool (here: every cell), trained once
    pool = sample_scenes(np.random.default_rng(200), N_SYN)
    _, pool_model = fit_and_score(app, pool, rx, ry, seed=50, steps=STEPS)
    warm = new_proxy(51)
    small = pool.subset(np.arange(300))
    train(warm, pairs(app, small, np.random.default_rng(52)), steps=600, seed=51)
    g = torch.Generator().manual_seed(0)
    proj_r = (torch.randn(32, 576, generator=g) / 32 ** 0.5).to(DEV)
    proj_h = (torch.randn(32, 1024, generator=g) / 32 ** 0.5).to(DEV)
    ref_feat = model_features(pool_model, rx)
    ref_grad = grad_features(warm, rx, ry, proj_r, proj_h)

    rows = {}
    per_item = {}
    for di, (name, w) in enumerate(D.items()):
        errs = []
        syn = sample_scenes(np.random.default_rng(300 + di), N_SYN, w)
        for seed in SEEDS:
            e, _ = fit_and_score(app, syn, rx, ry, seed=seed, steps=STEPS)
            errs.append(e)
        err = np.mean(errs, 0)
        seed_sd = np.std([np.log(e.mean(1) / oracle.mean(1)) for e in errs], 0).mean()
        gap = np.log(err.mean(1) / oracle.mean(1))
        gap_far = np.log(err[:, FAR].mean(1) / oracle[:, FAR].mean(1))
        gap_near = np.log(err[:, 0] / oracle[:, 0])

        sx, sbag, scam = syn_rows(syn, 400)
        # synthetic rows for the model-aware spaces: their own targets
        sy = np.stack([view(render_slots(app, syn), scam + d) for d in DELTAS], 1)
        counts = facet_counts(syn, ref)
        scores = {
            "appearance_knn": knn_margin(pca.transform(rx), pca.transform(sx)),
            "content_knn": knn_margin(bag_of_objects(ref, rcam) + 1e-3 * rng.normal(size=(N_REF, len(OBJECTS))),
                                      sbag + 1e-3 * rng.normal(size=sbag.shape)),
            "room_count": -np.log1p(counts["room"]),
            "min_single_facet": -np.log1p(counts["min_single"]),
            "min_facet_pair": -np.log1p(counts["min_pair"]),
            "cell_count": -np.log1p(counts["cell"]),
            "model_feature_knn": knn_margin(ref_feat, model_features(pool_model, sx)),
            "gradient_knn": knn_margin(ref_grad, grad_features(warm, sx, sy, proj_r, proj_h)),
        }
        per_item[name] = {"gap": gap, "gap_far": gap_far, "gap_near": gap_near, **scores}
        rows[name] = {
            "mean_gap": float(gap.mean()),
            "mean_gap_far": float(gap_far.mean()),
            "mean_gap_near": float(gap_near.mean()),
            "seed_sd_of_item_gap": float(seed_sd),
            "share_items_gap_over_0.2": float((gap > 0.2).mean()),
        }
        print(name, {k: round(v, 3) for k, v in rows[name].items()}, flush=True)

    # how well each score tracks the gap
    names = [n for n in D if n != "full"]
    score_names = list(per_item["full"].keys())[3:]
    summary = {}
    for sc in score_names:
        within, within_far, aucs = [], [], []
        for n in names:
            p = per_item[n]
            if np.std(p[sc]) > 0:
                within.append(spearmanr(p[sc], p["gap"])[0])
                within_far.append(spearmanr(p[sc], p["gap_far"])[0])
            else:
                within.append(np.nan)
                within_far.append(np.nan)
            lab = p["gap"] > 0.2
            aucs.append(roc_auc_score(lab, p[sc]) if 0 < lab.sum() < len(lab) else np.nan)
        pooled_s = np.concatenate([per_item[n][sc] for n in D])
        pooled_g = np.concatenate([per_item[n]["gap"] for n in D])
        lab = pooled_g > 0.2
        summary[sc] = {
            "pooled_spearman": float(spearmanr(pooled_s, pooled_g)[0]),
            "pooled_auc_gap_over_0.2": float(roc_auc_score(lab, pooled_s)),
            "within_design_spearman_mean": float(np.nanmean(within)),
            "within_design_spearman_far_mean": float(np.nanmean(within_far)),
            "within_design_spearman": dict(zip(names, map(float, within))),
            "within_design_auc": dict(zip(names, map(float, aucs))),
        }
    # set level: mean score vs mean gap across designs
    set_level = {}
    for sc in score_names:
        m = [float(np.mean(per_item[n][sc])) for n in D]
        if sc.endswith("_knn"):
            m = [float(np.mean(per_item[n][sc] > 1)) for n in D]   # share uncovered, as the benchmark reports
        set_level[sc] = float(spearmanr(m, [rows[n]["mean_gap"] for n in D])[0])

    diner = (ref.room == ROOMS.index("restaurant")) & (ref.style == STYLES.index("retro"))
    diner_q = {n: {"diner_gap": float(per_item[n]["gap"][diner].mean()),
                   "diner_gap_far": float(per_item[n]["gap_far"][diner].mean()),
                   "other_gap": float(per_item[n]["gap"][~diner].mean())}
               for n in ("full", "no_diner", "living+restaurant", "living+bathroom", "no_restaurant", "no_retro")}

    result = {"designs": rows, "scores": summary, "set_level_spearman": set_level, "diner": diner_q,
              "settings": {"n_syn": N_SYN, "n_ref": N_REF, "seeds": list(SEEDS), "steps": STEPS}}
    (OUT / "exp1_predictors.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(OUT / "exp1_per_item.npz", **{f"{n}__{k}": v for n, p in per_item.items() for k, v in p.items()})

    print("\nscore                 pooled_rho  pooled_AUC  within_rho  within_rho_far  set_rho")
    for sc, s in summary.items():
        print(f"{sc:22s} {s['pooled_spearman']:10.3f} {s['pooled_auc_gap_over_0.2']:11.3f} "
              f"{s['within_design_spearman_mean']:11.3f} {s['within_design_spearman_far_mean']:15.3f} {set_level[sc]:8.3f}")
    print("\ndiner:", json.dumps(diner_q, indent=1))


if __name__ == "__main__":
    main()
