"""Image proxy, step 1c report: designs drawn with a noise field over the embedding, and control embeddings.

The analysis was fixed in PLAN.md ("Step 1c") before any of these designs was scored. Every predictor is
fitted on the 40 runs of steps 1 and 1b only and applied to the noise-field designs unchanged.

A **region** is one of 40 k-means clusters of the test photos (iterated DINOv2). A cell is one design and
one region (or one room type): the mean gap of its test photos, in points against the floor runs.

.venv/bin/python src/image-proxy/noise_report.py [nw]      nw: the distance-weighted designs (nw_NN)
Out: ROOT/report/noise.html, noise_summary.json, img/noise_*.png (works on the designs scored so far);
     for nw: noise_w.html, noise_w_summary.json, img/noise_w_*.png, with each design set against its
     unweighted twin (same starting noise, scale, contrast and draw).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import control_embeddings as C  # noqa: E402
import data as D  # noqa: E402
import designs as G  # noqa: E402
import mix_predictor as P  # noqa: E402
import mix_report as R  # noqa: E402
import score as S  # noqa: E402

N_REGIONS = 40
EMB = {"dinov2_iter": "DINOv2, iterated", "clip": "CLIP", "siglip": "SigLIP 2"}
CONTROLS = {"thumb8": "8 × 8 thumbnail", "mean_colour": "Mean colour", "pixel50": "Colour of the 50th pixel", "random": "Random vectors"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def regions(T: np.ndarray) -> np.ndarray:
    f = P.OUT / "test_regions.npy"
    if not f.exists():
        from sklearn.cluster import KMeans
        np.save(f, KMeans(N_REGIONS, n_init=4, random_state=0).fit_predict(T))
    return np.load(f)


def label_prediction(runs: list[str], cat: np.ndarray) -> dict:
    """Per photo: the sum over trained room types of step 1's leave-out effect on the photo's room type,
    times the share of that effect remaining at the design's count of the room type (step 1b's curve)."""
    m = json.loads((R.M.ROOT / "report" / "mix_summary.json").read_text())["main"]
    xs = [0] + [int(n) for n in m["curve"] if int(n) > 0] + [D.per_category([]), int(np.mean(m["full_share"]["photos"]))]
    ys = [1.0] + [v["share"][0] for n, v in m["curve"].items() if int(n) > 0] + [0.0, m["full_share"]["gap"][0] / m["step1_mean"]]
    out = {}
    for r in runs:
        counts = G.design(r)["per_category"]
        cell = {j: sum(np.interp(counts[c], xs, ys) * m["step1_table"][c][j] for c in D.TRAIN) for j in R.CATS}
        out[r] = np.array([cell[c] for c in cat])
    return out


def cells(v: dict, runs: list[str], groups: np.ndarray) -> np.ndarray:
    return np.array([[v[r][groups == g].mean() for g in np.unique(groups)] for r in runs])


def corr(a, b) -> float:
    a, b = np.ravel(a), np.ravel(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def main(prefix: str = "nz"):
    sfx = "" if prefix == "nz" else f"_{prefix[1:]}"
    cat = np.load(S.scores_dir("a") / "pretrained.npz")["category"]
    nt = len(cat)
    done = lambda r: R.scores(r, "ab") is not None                                 # noqa: E731
    fit = list(R.LEAVE.values()) + list(G.MIX)
    uniform = [r for r in G.NOISE if G.NOISE[r]["noise"]["steps"] == 0 and done(r)]
    family = [r for r in G.NOISE if r.startswith(prefix) and G.NOISE[r]["noise"]["steps"] > 0]
    field = [r for r in family if done(r)]
    nz = uniform + field
    gap = P.gaps(fit + nz, "ab")
    T, pool = P.vectors("dinov2_iter")
    reg = regions(T)
    scales = sorted({G.NOISE[r]["noise"]["steps"] for r in field})
    out = {"scored": len(field), "missing": [r for r in family if r not in field], "regions": N_REGIONS}

    # 1. uniform draws against the floor
    full = {r: R.scores(r, "ab") for r in R.FULL}
    null = [100 * (full[r] - np.mean([full[x] for x in R.FULL if x != r], 0)) for r in R.FULL]
    out["uniform"] = {"designs": len(uniform),
                      "region_cell_sd": float(np.std(cells(gap, uniform, reg))) if uniform else None,
                      "room_cell_sd": float(np.std(cells(gap, uniform, cat))) if uniform else None,
                      "mean_gap": float(np.mean([gap[r].mean() for r in uniform])) if uniform else None,
                      "seed_region_cell_sd": float(np.std([[n[reg == g].mean() for g in range(N_REGIONS)] for n in null])),
                      "seed_room_cell_sd": float(np.std([[n[cat == c].mean() for c in R.CATS] for n in null]))}
    if not field:
        (R.M.ROOT / "report" / f"noise{sfx}_summary.json").write_text(json.dumps(out, indent=1))
        print("no field design scored yet")
        return

    def score(pred: dict) -> dict:
        res = {"regions": corr(cells(pred, field, reg), cells(gap, field, reg)), "room_types": corr(cells(pred, field, cat), cells(gap, field, cat)),
               "photos": corr(np.concatenate([pred[r] for r in field]), np.concatenate([gap[r] for r in field])), "by_scale": {}}
        for s in scales:
            rs = [r for r in field if G.NOISE[r]["noise"]["steps"] == s]
            res["by_scale"][s] = {"regions": corr(cells(pred, rs, reg), cells(gap, rs, reg)),
                                  "photos": corr(np.concatenate([pred[r] for r in rs]), np.concatenate([gap[r] for r in rs]))}
        return res

    results, keep = {}, {}
    for name, label in EMB.items():                                               # 2. the predictor, nothing refitted
        Te, pe = (T, pool) if name == "dinov2_iter" else P.vectors(name)
        feat = P.features(Te, pe, fit + nz)
        for model, (pred, cfg) in P.fit_predict(feat, gap, fit, nz).items():
            results[f"{label} / {'soft count' if model == 'density' else 'distance to 5th nearest'}"] = {**score(pred), **cfg}
            if name == "dinov2_iter" and model == "density":
                keep = {"pred": pred, "x": {r: np.log(cfg["eps"] + feat[r]["n_floor"][cfg["tau"]]) - np.log(cfg["eps"] + feat[r]["n"][cfg["tau"]]) for r in nz}}
        print(label, "done", flush=True)
    results["Room-type counts (labels)"] = score(label_prediction(nz, cat))      # 3. labels
    ctrl = C.build()                                                              # 4. control embeddings
    for name, label in CONTROLS.items():
        X = ctrl[name]
        Tc, dist = X[:nt].astype(np.float64), {}
        for k, c in enumerate(D.TRAIN):
            Pc = X[nt + k * D.N_POOL_MAX: nt + (k + 1) * D.N_POOL_MAX].astype(np.float64)
            dist[c] = np.sqrt(np.clip((Tc ** 2).sum(1)[:, None] + (Pc ** 2).sum(1)[None] - 2 * Tc @ Pc.T, 0, None)).astype(np.float32)
        sc = float(np.median(np.concatenate([d[::7, ::7].ravel() for d in dist.values()])))
        feat = P.features(None, None, fit + nz, dist={c: d / sc for c, d in dist.items()}, taus=C.TAUS)
        pred, cfg = P.fit_predict(feat, gap, fit, nz)["density"]
        results[f"{label} / soft count"] = {**score(pred), **cfg}
        print(label, "done", flush=True)
    out["predictors"] = results

    # 5. gap against the predictor's input, per scale
    edges = [-9, -0.05, 0.05, 0.15, 0.3, 0.5, 0.8, 1.2, 9]
    bins = {}
    for s in scales:
        rs = [r for r in field if G.NOISE[r]["noise"]["steps"] == s]
        x, y = np.concatenate([keep["x"][r] for r in rs]), np.concatenate([gap[r] for r in rs])
        bins[s] = [{"from": a, "to": b, "n": int(((x > a) & (x <= b)).sum()), "x": float(x[(x > a) & (x <= b)].mean()) if ((x > a) & (x <= b)).any() else None,
                    "gap": float(y[(x > a) & (x <= b)].mean()) if ((x > a) & (x <= b)).any() else None,
                    "se": float(y[(x > a) & (x <= b)].std() / np.sqrt(max(1, ((x > a) & (x <= b)).sum())))} for a, b in zip(edges[:-1], edges[1:])]
    out["bins"] = bins
    out["designs"] = {r: {**G.NOISE[r]["noise"], "per_category": G.NOISE[r]["per_category"], "mean_gap": float(gap[r].mean()),
                          "region_cells_r": corr(cells(keep["pred"], [r], reg), cells(gap, [r], reg))} for r in field}
    rep = R.M.ROOT / "report"
    twins_html = ""
    if prefix != "nz":                                                            # each design against its unweighted twin
        same = lambda a, b: all(G.NOISE[a]["noise"][k] == G.NOISE[b]["noise"][k] for k in ("steps", "beta", "draw"))   # noqa: E731
        twin = {r: next(z for z in G.NOISE if z.startswith("nz_") and same(z, r)) for r in field}
        tg = P.gaps(sorted(set(twin.values())), "ab")
        mem = {r: np.concatenate([np.isin(np.arange(D.N_POOL_MAX), v) for v in P.members(r).values()]) for r in [*field, *twin.values()]}
        base = json.loads((rep / "noise_summary.json").read_text())["predictors"]
        key = f"{EMB['dinov2_iter']} / soft count"
        out["twins"] = {}
        for s in scales:
            rs = [r for r in field if G.NOISE[r]["noise"]["steps"] == s]
            out["twins"][s] = {"dropped_shared": float(np.mean([(~mem[r] & ~mem[twin[r]]).sum() / (~mem[r]).sum() for r in rs])),
                               "observed_region_cells_r": corr(cells(gap, rs, reg), cells(tg, [twin[r] for r in rs], reg)),
                               "predictor_weighted": results[key]["by_scale"][s]["regions"], "predictor_unweighted": base[key]["by_scale"][str(s)]["regions"],
                               "labels_weighted": results["Room-type counts (labels)"]["by_scale"][s]["regions"],
                               "labels_unweighted": base["Room-type counts (labels)"]["by_scale"][str(s)]["regions"],
                               "cell_sd_weighted": float(cells(gap, rs, reg).std()), "cell_sd_unweighted": float(cells(tg, [twin[r] for r in rs], reg).std())}
        trow = "".join(f"<tr><td>{s} steps</td><td>{v['dropped_shared']:.0%}</td><td>{v['observed_region_cells_r']:.2f}</td><td>{v['predictor_unweighted']:.2f}</td>"
                       f"<td>{v['predictor_weighted']:.2f}</td><td>{v['labels_unweighted']:.2f}</td><td>{v['labels_weighted']:.2f}</td></tr>" for s, v in out["twins"].items())
        twins_html = f"""<h2>Against the unweighted designs</h2><p>Each design shares its starting noise, scale, contrast and draw with an unweighted design.</p>
<table><tr><th>scale</th><th>dropped photos shared with the twin</th><th>measured region cells, weighted against twin</th><th>predictor, unweighted</th>
<th>predictor, weighted</th><th>labels, unweighted</th><th>labels, weighted</th></tr>{trow}</table>"""
    (rep / f"noise{sfx}_summary.json").write_text(json.dumps(out, indent=1))

    # charts
    img = rep / "img"
    fig, axs = plt.subplots(1, len(scales), figsize=(3.6 * len(scales), 3.9), sharex=True, sharey=True)
    pc, oc = cells(keep["pred"], field, reg), cells(gap, field, reg)
    lim = [min(pc.min(), oc.min()) - 0.02, max(pc.max(), oc.max()) + 0.02]
    for ax, s in zip(np.atleast_1d(axs), scales):
        R.axes(ax)
        sel = [i for i, r in enumerate(field) if G.NOISE[r]["noise"]["steps"] == s]
        ax.scatter(pc[sel].ravel(), oc[sel].ravel(), s=12, color=SERIES[0], alpha=0.7, linewidths=0)
        ax.plot(lim, lim, color=R.INK2, lw=0.8, ls="--")
        ax.set_title(f"{s} steps: r = {corr(pc[sel], oc[sel]):.2f}", fontsize=10, color=R.INK, loc="left")
    fig.supxlabel("predicted gap of a region, from embeddings alone (points)", color=R.INK2, fontsize=10)
    fig.supylabel("observed gap (points)", color=R.INK2, fontsize=10)
    fig.tight_layout()
    fig.savefig(img / f"noise{sfx}_regions.png", dpi=130, facecolor=R.SURFACE)
    plt.close(fig)

    order = [k for k in results if k.endswith("soft count") or "labels" in k]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(order) + 1.2))
    R.axes(ax)
    vals = [results[k]["regions"] for k in order]
    ax.barh(range(len(order)), vals, 0.6, color=[SERIES[0] if k.split(" /")[0] in EMB.values() else R.GREY for k in order])
    for i, v in enumerate(vals):
        ax.text(max(v, 0) + 0.012, i, f"{v:.2f}", va="center", fontsize=9, color=R.INK)
    ax.set_yticks(range(len(order)), [k.replace(" / soft count", "") for k in order], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color=R.INK2, lw=0.8)
    ax.set_xlim(min(-0.1, min(vals) - 0.05), 1.05)
    ax.set_xlabel("correlation with the measured gaps over region cells", color=R.INK2)
    fig.tight_layout()
    fig.savefig(img / f"noise{sfx}_embeddings.png", dpi=130, facecolor=R.SURFACE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    R.axes(ax)
    for s, col in zip(scales, SERIES):
        b = [q for q in bins[s] if q["n"] >= 50]
        ax.errorbar([q["x"] for q in b], [q["gap"] for q in b], yerr=[1.96 * q["se"] for q in b], fmt="o-", color=col, lw=2, ms=5, label=f"{s} steps")
    ax.axhline(0, color=R.INK2, lw=0.8)
    ax.set_xlabel("drop in the log soft count of nearby training photos (floor set → design set)", color=R.INK2)
    ax.set_ylabel("mean gap of the photos (points)", color=R.INK2)
    ax.legend(fontsize=9, frameon=False, title="field scale")
    fig.tight_layout()
    fig.savefig(img / f"noise{sfx}_density.png", dpi=130, facecolor=R.SURFACE)
    plt.close(fig)

    def row(k, v):
        sc = "".join(f"<td>{v['by_scale'][s]['regions']:.2f}</td>" for s in scales)
        return f"<tr><td>{k}</td><td>{v['regions']:.2f}</td><td>{v['room_types']:.2f}</td><td>{v['photos']:.2f}</td>{sc}</tr>"

    u = out["uniform"]
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Image proxy: step 1c</title><style>{R.CSS}</style></head><body>
<h1>Image proxy, step 1c: designs not tied to room types</h1>
<p>{len(family)} fine-tunes{' (distance-weighted field)' if sfx else ''} whose 15,000 training photos were drawn with a smooth random field over the embedding, so designs differ by
region of the embedding and not by room type. Every predictor below was fitted on the 40 earlier runs only. A region is one of
{N_REGIONS} clusters of the test photos; a cell is one design and one region.</p>
{f"<p><b>Not scored yet:</b> {', '.join(out['missing'])}.</p>" if out['missing'] else ''}
<h2>The designs</h2><img src="img/noise{sfx}_designs.png">{twins_html}
<h2>1. Uniform draws</h2>
<p>{u['designs']} designs with no field: mean gap {u['mean_gap']:+.3f} points; SD of a region cell {u['region_cell_sd']:.3f} (seed noise alone
{u['seed_region_cell_sd']:.3f}); SD of a room-type cell {u['room_cell_sd']:.3f} (seed noise {u['seed_room_cell_sd']:.3f}).</p>
<h2>2. Does the predictor carry over?</h2><img src="img/noise{sfx}_regions.png">
<h2>3 and 4. Embeddings, labels and controls</h2><img src="img/noise{sfx}_embeddings.png">
<div class=scroll><table><tr><th>predictor</th><th>region cells</th><th>room-type cells</th><th>photos</th>{''.join(f'<th>regions, {s} steps</th>' for s in scales)}</tr>
{''.join(row(k, v) for k, v in results.items())}</table></div>
<h2>5. Gap against local density</h2><img src="img/noise{sfx}_density.png">
</body></html>"""
    (rep / f"noise{sfx}.html").write_text(page)
    print(rep / f"noise{sfx}.html", "| scored", len(field), "of", len(family))
    for k, v in results.items():
        print(f"{k:45s} regions {v['regions']:+.2f}  rooms {v['room_types']:+.2f}  photos {v['photos']:+.2f}  by scale {[round(v['by_scale'][s]['regions'], 2) for s in scales]}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
