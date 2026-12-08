"""A predictor of the proxy's leave-out effects, trained on image embeddings.

**What it predicts:** for a test photo i and a category c left out of training, the gain the photo
loses (the proxy's step 1 effect, in points).

**Form:** a soft version of the benchmark's nearest-neighbour score, with parts that can be trained.

    z = normalise(W V x)                         a photo's vector in the predictor's space
    w_ij = softmax_j(z_i . z_j / tau)             how much training photo j matters to test photo i
    share_c(i) = sum of w_ij over training photos j of category c
    prediction = a * share_c(i) * s(x_i) + b

V is a fixed projection to M dimensions (the top singular vectors of the training photos' vectors).
The same a, b, tau, W and s serve every left-out category, so the predictor applies to a category it
was never fitted on.

**Models, each on every embedding:**
- `share10`: no fitting. The share of the photo's 10 nearest training photos that are of category c
  (the best per-photo score in benchmark_check.py).
- `soft`: the embedding as it is (no V, no W); only tau, a and b are fitted.
- `metric`: W is fitted too, starting from the identity.
- `metric_sens`: W, and a per-photo sensitivity s(x) = softplus(u . Vx + v), starting at 1.

**Test (fixed before running):** nothing is tested on what it was fitted to.
- Photos: 60% of the test photos are for fitting, 40% for evaluation, split by a hash of the id.
- Categories: ten folds. Each fold fits on nine leave-out runs and predicts the tenth, so the
  left-out category of the evaluation is new to the predictor.
- Scores, on evaluation photos of the held-out run:
  - rank correlation with the proxy's effect across photos: all, the left-out category's own, others;
  - the 10 x 15 table assembled from the ten held-out rows, correlated with the proxy's table.
- Also reported: the same on evaluation photos of the nine runs it was fitted on (new photos only).

.venv/bin/python src/image-proxy/predictor.py
Out: ROOT/predictor/{results.json, metric_<embedding>.pt (W, V, tau fitted on all ten runs)}, and
ROOT/report/predictor.html with its charts.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import benchmark_check as B  # noqa: E402
import data as D  # noqa: E402

OUT = B.ROOT / "predictor"
DEV = "cuda"
M = 128                      # dimensions of the fitted space
STEPS, BATCH, LR = 1500, 2048, 3e-3
DECAY = 1e-2                 # pull of W towards the identity
EMBEDDINGS = {"dinov2": "DINOv2", "dinov2_iter": "DINOv2, iterated", "clip": "CLIP", "siglip": "SigLIP 2"}
MODELS = {"share10": "Share of 10 nearest (not fitted)", "soft": "Soft share, temperature fitted", "metric": "Fitted metric",
          "metric_sens": "Fitted metric and sensitivity"}
CATS = B.CATS


def fit_mask(ids) -> np.ndarray:
    """True for the 60% of test photos used for fitting."""
    return np.array([int(hashlib.sha1(("fit|" + str(i)).encode()).hexdigest(), 16) % 10 < 6 for i in ids])


class Predictor(torch.nn.Module):
    def __init__(self, kind: str, V: torch.Tensor | None):
        super().__init__()
        self.kind = kind
        self.V = V                                                # d x M, fixed (None: the embedding as it is)
        m = V.shape[1] if V is not None else 0
        self.W = torch.nn.Parameter(torch.eye(m, device=DEV)) if kind in ("metric", "metric_sens") else None
        self.log_tau = torch.nn.Parameter(torch.tensor(np.log(0.05), device=DEV, dtype=torch.float32))
        self.a = torch.nn.Parameter(torch.tensor(0.1, device=DEV))
        self.b = torch.nn.Parameter(torch.tensor(0.0, device=DEV))
        if kind == "metric_sens":
            self.u = torch.nn.Parameter(torch.zeros(m, device=DEV))
            self.v = torch.nn.Parameter(torch.tensor(0.5413, device=DEV))        # softplus(0.5413) = 1

    def z(self, X):
        if self.V is None:
            return X
        P = X @ self.V
        return F.normalize(P @ self.W.T if self.W is not None else P, dim=-1)

    def forward(self, Xt, Ztr, onehot):
        """Predicted effect [photos, categories] for test vectors Xt against training vectors Ztr."""
        share = torch.softmax(self.z(Xt) @ Ztr.T / self.log_tau.exp(), dim=1) @ onehot
        if self.kind == "metric_sens":
            share = share * F.softplus((Xt @ self.V) @ self.u + self.v)[:, None]
        return self.a * share + self.b

    def penalty(self):
        return DECAY * ((self.W - torch.eye(len(self.W), device=DEV)) ** 2).sum() if self.W is not None else 0.0


def train(kind, Xt, Xtr, onehot, Y, fit, rows, V, seed=0):
    """Fit one predictor on the fitting photos and the given leave-out runs. Y: [photos, 10]."""
    torch.manual_seed(seed)
    model = Predictor(kind, V if kind != "soft" else None)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    idx = torch.where(fit)[0]
    g = torch.Generator(device=DEV).manual_seed(seed)
    for _ in range(STEPS):
        b = idx[torch.randint(0, len(idx), (BATCH,), generator=g, device=DEV)]
        pred = model(Xt[b], model.z(Xtr), onehot)
        loss = ((pred - Y[b])[:, rows] ** 2).mean() + model.penalty()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict(model, Xt, Xtr, onehot):
    Ztr = model.z(Xtr)
    return torch.cat([model(Xt[s:s + 4096], Ztr, onehot) for s in range(0, len(Xt), 4096)]).cpu().numpy()


def scores(pred_row, eff_row, own, ev):
    """Rank correlations across evaluation photos for one leave-out run."""
    from scipy.stats import spearmanr
    out = {}
    for name, m in (("all", ev), ("own", ev & own), ("others", ev & ~own)):
        out[name] = float(spearmanr(pred_row[m], eff_row[m])[0]) if pred_row[m].std() > 0 else float("nan")
    return out


def table_corr(P, E):
    from scipy.stats import pearsonr
    nT = len(D.TRAIN)
    diag = np.eye(nT, len(CATS), dtype=bool)
    never = np.tile(~np.isin(CATS, D.TRAIN), (nT, 1))
    return {k: float(pearsonr(P[m], E[m])[0]) for k, m in (("all", np.ones_like(diag)), ("off_diagonal", ~diag), ("never_trained", never))}


def main():
    from scipy.stats import spearmanr
    OUT.mkdir(parents=True, exist_ok=True)
    ph = B.photos()
    eff, ids, cat = B.proxy_effects()
    idx = {p["id"]: i for i, p in enumerate(ph) if p["role"] == "test"}
    t_rows = np.array([idx[i] for i in ids])
    pool = [(i, p) for i, p in enumerate(ph) if p["role"] == "pool" and p["rank"] < D.per_category([])]
    p_rows = np.array([i for i, _ in pool])
    p_cat = np.array([D.TRAIN.index(p["cat"]) for _, p in pool])
    fit_np = fit_mask(ids)
    ev = ~fit_np
    Y_np = np.stack([eff[c]["all"] for c in D.TRAIN], 1)                              # photos x 10
    is_cat = {c: cat == c for c in CATS}
    E_ev = np.array([[Y_np[ev & is_cat[j], r].mean() for j in CATS] for r in range(len(D.TRAIN))])
    rel = []
    for r, c in enumerate(D.TRAIN):
        m = ev & is_cat[c]
        rho = spearmanr(eff[c]["d0"][m], eff[c]["d1"][m])[0]
        rel.append(2 * rho / (1 + rho))
    out = {"models": MODELS, "embeddings": EMBEDDINGS, "fit_photos": int(fit_np.sum()), "eval_photos": int(ev.sum()),
           "ceiling_own": float(np.sqrt(np.mean(rel))), "results": {}, "settings": {"M": M, "steps": STEPS, "batch": BATCH, "lr": LR, "decay": DECAY}}
    Y = torch.tensor(Y_np, device=DEV, dtype=torch.float32)
    fit = torch.tensor(fit_np, device=DEV)
    onehot = F.one_hot(torch.tensor(p_cat, device=DEV), len(D.TRAIN)).float()
    all_rows = list(range(len(D.TRAIN)))
    for e in EMBEDDINGS:
        t0 = time.time()
        X = B.embedding(e)
        Xt = torch.tensor(X[t_rows], device=DEV)
        Xtr = torch.tensor(X[p_rows], device=DEV)
        V = torch.linalg.svd(Xtr, full_matrices=False)[2][:M].T.contiguous()         # d x M, from the training photos
        res = {}
        # not fitted: share of the 10 nearest
        near = torch.topk(Xt @ Xtr.T, 10, dim=1).indices
        P10 = onehot[near].mean(1).cpu().numpy()
        res["share10"] = {"held_out": {k: float(np.nanmean([scores(P10[:, r], Y_np[:, r], is_cat[c], ev)[k] for r, c in enumerate(D.TRAIN)])) for k in ("all", "own", "others")},
                          "table": table_corr(np.array([[P10[ev & is_cat[j], r].mean() for j in CATS] for r in all_rows]), E_ev)}
        for kind in ("soft", "metric", "metric_sens"):
            held = {"all": [], "own": [], "others": []}
            seen = {"all": [], "own": [], "others": []}
            Ptab = np.zeros((len(D.TRAIN), len(CATS)))
            taus = []
            for r, c in enumerate(D.TRAIN):
                rows = [x for x in all_rows if x != r]
                model = train(kind, Xt, Xtr, onehot, Y, fit, rows, V)
                P = predict(model, Xt, Xtr, onehot)
                s = scores(P[:, r], Y_np[:, r], is_cat[c], ev)
                for k in held:
                    held[k].append(s[k])
                Ptab[r] = [P[ev & is_cat[j], r].mean() for j in CATS]
                for r2 in rows:
                    s2 = scores(P[:, r2], Y_np[:, r2], is_cat[D.TRAIN[r2]], ev)
                    for k in seen:
                        seen[k].append(s2[k])
                taus.append(float(model.log_tau.exp()))
            res[kind] = {"held_out": {k: float(np.nanmean(v)) for k, v in held.items()}, "held_out_by_run": held,
                         "seen_runs": {k: float(np.nanmean(v)) for k, v in seen.items()},
                         "table": table_corr(Ptab, E_ev), "table_values": Ptab.round(4).tolist(), "tau": float(np.mean(taus))}
            print(e, kind, "held-out own %.3f all %.3f | seen runs own %.3f | table %s | tau %.3f" % (
                res[kind]["held_out"]["own"], res[kind]["held_out"]["all"], res[kind]["seen_runs"]["own"],
                {k: round(v, 2) for k, v in res[kind]["table"].items()}, res[kind]["tau"]), flush=True)
        out["results"][e] = res
        final = train("metric", Xt, Xtr, onehot, Y, torch.ones_like(fit), all_rows, V)   # all runs, all photos: for later use
        torch.save({"V": V.cpu(), "W": final.W.detach().cpu(), "tau": float(final.log_tau.exp()), "a": float(final.a), "b": float(final.b)},
                   OUT / f"metric_{e}.pt")
        print(e, "share10", res["share10"], f"({time.time() - t0:.0f} s)", flush=True)
    out["proxy_table_eval"] = E_ev.round(4).tolist()
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    print(OUT / "results.json")


if __name__ == "__main__":
    main()
