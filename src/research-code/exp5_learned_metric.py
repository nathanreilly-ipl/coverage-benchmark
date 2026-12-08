"""Experiment 5: can proxy gaps teach the benchmark's space, for designs it never saw?

Takes experiment 1's per-item gaps (MLP proxy) as labels. It learns a linear map W on the
appearance embedding (pixel PCA, 32 dims) so that the k-NN margin, computed with the benchmark's
rule in W-space, correlates with the gap. Evaluation is leave-one-design-out: W is fitted on the
other designs' items and scored on the held-out design's. W is low rank (r), initialised at the
identity's top-r rows, and fitted by Adam on the Pearson correlation between log margin and gap,
with a soft minimum for the nearest synthetic row.

This mirrors what section 5.2 of the report proposes for coverage-iterate: proxy labels in place
of human pairs, and a whole metric in place of per-direction tests.

Needs exp1's results/exp1_per_item.npz.
uv run python src/research-code/exp5_learned_metric.py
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
from exp1_predictors import N_REF, N_SYN, designs  # noqa: E402
from facet_world import DEV, K, items, knn_margin, make_appearance, render_slots, sample_scenes, view  # noqa: E402

OUT = Path(__file__).parent / "results"
RANKS = (4, 8, 32)
KNN = 5


def soft_margin(W, ref, syn, tau=0.02):
    """The k-NN margin in W-space, with a soft minimum over synthetic rows."""
    r = ref @ W.T
    s = syn @ W.T
    d_rs = torch.cdist(r, s)
    nn = -tau * torch.logsumexp(-d_rs / tau, 1)
    d_rr = torch.cdist(r, r) + torch.eye(len(r), device=r.device) * 1e6
    radius = torch.kthvalue(d_rr, KNN, 1).values
    return torch.log(nn.clamp_min(1e-6) / radius.clamp_min(1e-6))


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-9)


def main():
    app = make_appearance(0)
    rng = np.random.default_rng(10)
    ref = sample_scenes(rng, N_REF)
    rx, ry, rcam = items(app, ref, rng)
    D = designs(np.random.default_rng(11))
    broad = sample_scenes(np.random.default_rng(12), 5000)
    cam = np.random.default_rng(13).integers(0, K, len(broad))
    pca = PCA(32, random_state=0).fit(view(render_slots(app, broad), cam))
    per = np.load(OUT / "exp1_per_item.npz")

    def emb(x):
        e = pca.transform(x)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    ref_e = torch.tensor(emb(rx), dtype=torch.float32, device=DEV)
    data = {}
    for di, (name, w) in enumerate(D.items()):
        if name == "full":
            continue
        syn = sample_scenes(np.random.default_rng(300 + di), N_SYN, w)
        scam = np.random.default_rng(400).integers(0, K, len(syn))
        data[name] = (torch.tensor(emb(view(render_slots(app, syn), scam)), dtype=torch.float32, device=DEV),
                      torch.tensor(per[f"{name}__gap"], dtype=torch.float32, device=DEV))
    names = list(data)

    # sanity: the unlearned margin matches exp1's appearance score
    base = {n: knn_margin(ref_e.cpu().numpy(), data[n][0].cpu().numpy()) for n in names}

    def evaluate(scores, n):
        g = data[n][1].cpu().numpy()
        lab = g > 0.2
        auc = roc_auc_score(lab, scores) if 0 < lab.sum() < len(lab) else np.nan
        return float(spearmanr(scores, g)[0]), float(auc)

    res = {"identity": {n: evaluate(base[n], n) for n in names}}
    for r in RANKS:
        res[f"learned_rank_{r}"] = {}
        for held in names:
            train = [n for n in names if n != held]
            torch.manual_seed(0)
            W = torch.nn.Parameter((torch.eye(32)[:r].clone() + 0.01 * torch.randn(r, 32)).to(DEV))
            opt = torch.optim.Adam([W], lr=0.01)
            for step in range(200):
                loss = 0
                for n in train:
                    syn_e, gap = data[n]
                    loss = loss - pearson(soft_margin(W, ref_e, syn_e), gap)
                opt.zero_grad()
                (loss / len(train)).backward()
                opt.step()
            with torch.no_grad():
                Wn = W.detach().cpu().numpy()
                m = knn_margin(ref_e.cpu().numpy() @ Wn.T, data[held][0].cpu().numpy() @ Wn.T)
            res[f"learned_rank_{r}"][held] = evaluate(m, held)
            print(r, held, res["identity"][held], res[f"learned_rank_{r}"][held], flush=True)

    summary = {k: {"within_design_spearman_mean": float(np.mean([v[n][0] for n in names])),
                   "auroc_mean": float(np.nanmean([v[n][1] for n in names]))} for k, v in res.items()}
    (OUT / "exp5_learned_metric.json").write_text(json.dumps({"per_design": res, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
