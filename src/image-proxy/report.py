"""Image proxy, step 1 report: does leaving a scene type out of training cost that type's test photos?

Reads ROOT/scores/*.npz (score.py). A photo's score is its mean log loss on the hidden half, over its
two masks, the noise levels and the draws. A run's change for a photo is its score minus the
pretrained model's: -0.05 is about 5% lower loss.

**Leave-out effect (fixed in PLAN.md before any run was scored).** For a run that left category c out:
per test photo, its change minus the mean change of the full runs (all categories, 3 seeds). Positive
means the photo lost gain. The test statistic is the mean of that over category c's test photos minus
its mean over the other trained categories' test photos.

**Noise floor.** The same statistic with a full run in place of the leave-out run (against the mean of
the other full runs), for every category: what the statistic does when nothing was left out.

.venv/bin/python src/image-proxy/report.py
Out: ROOT/report/index.html, summary.json, img/
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import designs as G  # noqa: E402
import model as M  # noqa: E402
import score as S  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
CATS = D.TRAIN + D.TEST_ONLY
CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1250px;margin:0 auto;padding:20px 16px;background:#fcfcfb;color:#0b0b0b}
h2{border-top:1px solid #e4e3de;padding-top:18px;margin-top:32px} img{max-width:100%;border-radius:4px}
table{border-collapse:collapse} td,th{padding:4px 7px;border-bottom:1px solid #e4e3de;vertical-align:top;font-size:13px;text-align:right}
td:first-child,th:first-child{text-align:left} p,li{color:#52514e;max-width:85ch} small{color:#52514e}
.scroll{overflow-x:auto} .samples td{padding:2px;border:0} .samples img{width:150px;display:block;border-radius:2px}
.samples th{font-size:11px;text-align:center;max-width:150px}
.stats{display:flex;gap:12px;flex-wrap:wrap} .stat{border:1px solid #e4e3de;border-radius:8px;padding:8px 14px;background:#fff}
.stat b{display:block;font-size:22px}"""


def pct(x):
    return 100 * (np.exp(x) - 1)


def load(run: str):
    p = M.ROOT / "scores" / f"{run}.npz"
    return np.load(p) if p.exists() else None


def photo_score(z, draws=slice(None)) -> np.ndarray:
    return np.log(z["hidden"][..., draws]).mean(axis=(1, 2, 3))


def boot_diff(d: np.ndarray, a: np.ndarray, b: np.ndarray, n=2000, seed=0):
    """mean(d[a]) - mean(d[b]) with a 95% interval from resampling photos."""
    rng = np.random.default_rng(seed)
    x, y = d[a], d[b]
    bs = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(n)]
    return float(x.mean() - y.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    base = load("pretrained")
    assert base is not None, "score the pretrained model first"
    cat = base["category"]
    is_cat = {c: cat == c for c in CATS}
    s0 = photo_score(base)
    change = {}
    for r in G.DESIGNS:
        z = load(r)
        if z is not None:
            assert (z["ids"] == base["ids"]).all()
            change[r] = photo_score(z) - s0
    missing = [r for r in G.DESIGNS if r not in change]
    full = [r for r in change if not G.DESIGNS[r]["leave_out"]]
    rep = M.ROOT / "report"
    img = rep / "img"
    img.mkdir(parents=True, exist_ok=True)
    out = {"missing": missing, "photos": {c: int(m.sum()) for c, m in is_cat.items()}}

    # how much each category gains from the full runs, and the hidden/visible check on the pretrained model
    out["pretrained"] = {c: {"hidden": float(np.exp(np.log(base["hidden"][m]).mean())), "visible": float(np.exp(np.log(base["visible"][m]).mean()))}
                         for c, m in is_cat.items()}
    out["full"] = {r: {c: float(change[r][m].mean()) for c, m in is_cat.items()} for r in full}

    # reliability of a photo's change across the two draws, within category (first full run)
    if full:
        z = load(full[0])
        a = photo_score(z, slice(0, 1)) - photo_score(base, slice(0, 1))
        b = photo_score(z, slice(1, 2)) - photo_score(base, slice(1, 2))
        rel = [spearmanr(a[m], b[m])[0] for m in is_cat.values()]
        out["reliability"] = {"per_photo_change": float(np.mean([2 * r / (1 + r) for r in rel]))}
        a, b = photo_score(base, slice(0, 1)), photo_score(base, slice(1, 2))
        rel = [spearmanr(a[m], b[m])[0] for m in is_cat.values()]
        out["reliability"]["per_photo_score"] = float(np.mean([2 * r / (1 + r) for r in rel]))

    def effects(run: str, ref: list[str]) -> dict:
        """Per category: mean of (run's change - mean change of ref runs)."""
        d = change[run] - np.mean([change[r] for r in ref], 0)
        return d, {c: float(d[m].mean()) for c, m in is_cat.items()}

    def contrast(d: np.ndarray, c: str):
        others = np.isin(cat, [x for x in D.TRAIN if x != c])
        return boot_diff(d, is_cat[c], others)

    out["leave_out"], out["null"] = {}, {}
    if len(full) >= 2:
        for r in change:
            lo = G.DESIGNS[r]["leave_out"]
            if not lo:
                continue
            d, eff = effects(r, full)
            out["leave_out"][r] = {"category": lo[0], "seed": G.DESIGNS[r]["seed"], "effects": eff, "contrast": contrast(d, lo[0])}
        for r in full:                                       # a full run against the other full runs: nothing left out
            d, eff = effects(r, [x for x in full if x != r])
            out["null"][r] = {"effects": eff, "contrast": {c: contrast(d, c)[0] for c in D.TRAIN}}
        null = np.array([v for r in out["null"].values() for v in r["contrast"].values()])
        out["null_sd"] = float(null.std()) if len(null) else None
        out["null_max"] = float(np.abs(null).max()) if len(null) else None
    (rep / "summary.json").write_text(json.dumps(out, indent=1))

    files = {}
    # chart 1: the leave-out statistic per category, against the noise floor
    los = [r for r in out["leave_out"] if G.DESIGNS[r]["seed"] == 0]
    if los:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, linewidth=0.6, axis="y")
        ax.set_axisbelow(True)
        if out.get("null_max") is not None:
            ax.axhspan(-100 * out["null_max"], 100 * out["null_max"], color="#d9d8d2", alpha=0.6, label="range when nothing is left out (full runs)")
        for i, r in enumerate(los):
            m, lo, hi = (100 * v for v in out["leave_out"][r]["contrast"])
            ax.bar(i, m, 0.62, color="#7a5cc7")
            ax.plot([i, i], [lo, hi], color=INK, lw=1)
        extra = [r for r in out["leave_out"] if G.DESIGNS[r]["seed"] != 0]
        for r in extra:
            i = [G.DESIGNS[x]["leave_out"][0] for x in los].index(out["leave_out"][r]["category"])
            ax.plot(i, 100 * out["leave_out"][r]["contrast"][0], "o", color="#eb6834", ms=6, label="other seeds" if r == extra[0] else None)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(los)), [G.DESIGNS[r]["leave_out"][0].replace("_", "\n") for r in los], fontsize=9)
        ax.set_ylabel("left-out category's lost gain, minus the\nother trained categories' (points)", color=INK2)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(img / "leave_out.png", dpi=130, facecolor=SURFACE)
        plt.close(fig)
        files["leave_out"] = "img/leave_out.png"

        # chart 2: the matrix, row = category left out, column = test category
        Mx = np.array([[100 * out["leave_out"][r]["effects"][c] for c in CATS] for r in los])
        fig, ax = plt.subplots(figsize=(13, 6.4))
        v = np.abs(Mx).max()
        im = ax.imshow(Mx, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_xticks(range(len(CATS)), [c.replace("_", " ") + ("" if c in D.TRAIN else " *") for c in CATS], fontsize=9,
                      rotation=40, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(los)), [G.DESIGNS[r]["leave_out"][0] for r in los], fontsize=9)
        for i in range(Mx.shape[0]):
            for j in range(Mx.shape[1]):
                ax.text(j, i, f"{Mx[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=INK if abs(Mx[i, j]) < 0.6 * v else "white")
        ax.set_ylabel("category left out of training", color=INK2)
        ax.set_xlabel("test photos' category (* never trained on in any run)", color=INK2)
        fig.colorbar(im, ax=ax, shrink=0.7, label="lost gain (points); red = worse without it")
        fig.tight_layout()
        fig.savefig(img / "matrix.png", dpi=130, facecolor=SURFACE)
        plt.close(fig)
        files["matrix"] = "img/matrix.png"

    # samples: every scored model's attempt on the fixed photos
    picks = S.sample_photos()
    cols = ["_real", "_input", "pretrained"] + [r for r in G.DESIGNS if (M.ROOT / "samples" / r).exists()]
    names = {"_real": "real", "_input": "shown to the model"}
    samp = ""
    if (M.ROOT / "samples" / "_real").exists():
        link = rep / "samples"
        if not link.exists():
            link.symlink_to(M.ROOT / "samples")
        head = "".join(f"<th>{html.escape(names.get(c, c))}</th>" for c in cols)
        rows = "".join("<tr>" + "".join(
            f"<td><img loading=lazy src='samples/{c}/{pid}.jpg'></td>" if (M.ROOT / 'samples' / c / f'{pid}.jpg').exists() else "<td></td>"
            for c in cols) + f"<td style='text-align:left'><small>{cat_}</small></td></tr>" for cat_, pid, _ in picks)
        samp = f"<div class=scroll><table class=samples><tr>{head}<th></th></tr>{rows}</table></div>"

    def row(label, vals):
        return f"<tr><td>{label}</td>" + "".join(f"<td>{v}</td>" for v in vals) + "</tr>"

    head = "".join(f"<th>{c.replace('_', ' ')}</th>" for c in CATS)
    t_full = "".join(row(r, [f"{pct(out['full'][r][c]):+.1f}%" for c in CATS]) for r in full)
    t_pre = row("hidden half", [f"{out['pretrained'][c]['hidden']:.3f}" for c in CATS]) + row("visible half", [f"{out['pretrained'][c]['visible']:.3f}" for c in CATS])
    t_lo = "".join(
        f"<tr><td>{v['category']} (seed {v['seed']})</td><td>{100 * v['effects'][v['category']]:+.2f}</td>"
        f"<td>{100 * np.mean([v['effects'][c] for c in D.TRAIN if c != v['category']]):+.2f}</td>"
        f"<td><b>{100 * v['contrast'][0]:+.2f}</b> <small>[{100 * v['contrast'][1]:+.2f}, {100 * v['contrast'][2]:+.2f}]</small></td></tr>"
        for v in out["leave_out"].values())
    n_pass = sum(v["contrast"][1] > (out.get("null_max") or 0) for r, v in out["leave_out"].items() if v["seed"] == 0)
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Image proxy: step 1</title><style>{CSS}</style></head><body>
<h1>Image proxy, step 1: leaving a scene type out of training</h1>
<p>Stable Diffusion 1.5 inpainting is shown half of a real photo and scored on its denoising loss for the hidden half. Each run
fine-tunes it (LoRA, {G.STEPS:,} steps of {G.BATCH} photos) on {D.SET_SIZE:,} Places365 training photos, then scores
{len(cat):,} held-out photos. Training and test photos are all real; only the categories trained on differ between runs.</p>
{f'<p><b>Not scored yet:</b> {", ".join(missing)}.</p>' if missing else ''}
<div class=stats><div class=stat><b>{len(change)}</b>fine-tunes scored</div><div class=stat><b>{len(cat):,}</b>test photos</div>
{f"<div class=stat><b>{n_pass} of {len(los)}</b>left-out categories clear the noise floor</div>" if los else ''}
{f"<div class=stat><b>{out['reliability']['per_photo_change']:.2f}</b>reliability of a photo's change</div>" if 'reliability' in out else ''}</div>
<h2>The test</h2>
<p>For the run that left a category out: each test photo's change minus its mean change in the full runs (positive = it lost
gain). The statistic is that, averaged over the left-out category's test photos, minus the same over the other trained
categories' test photos. The grey band is the range of the same statistic when nothing was left out.</p>
{f'<img src="{files["leave_out"]}">' if 'leave_out' in files else '<p>No leave-out run is scored yet.</p>'}
<table><tr><th>left out</th><th>its own test photos (points)</th><th>other trained categories</th><th>difference</th></tr>{t_lo}</table>
{f"<p>Noise floor: the statistic's SD over full runs is {100 * out['null_sd']:.2f} points, and its largest size {100 * out['null_max']:.2f}.</p>" if out.get('null_sd') is not None else ''}
<h2>Which test categories each left-out category costs</h2>
{f'<img src="{files["matrix"]}">' if 'matrix' in files else ''}
<p>Rows: the category left out. Columns: test photos' category, the last five never trained on in any run.</p>
<h2>What the full runs gain</h2>
<div class=scroll><table><tr><th>run</th>{head}</tr>{t_full}</table></div>
<p>Change in hidden-half loss against the pretrained model.</p>
<h2>The pretrained model</h2>
<div class=scroll><table><tr><th>loss</th>{head}</tr>{t_pre}</table></div>
<h2>Inpainting attempts, every model</h2>
<p>The same 12 test photos and the same noise for every model. The visible half is the photo's own; the other half is the
model's attempt.</p>
{samp}
</body></html>"""
    (rep / "index.html").write_text(page)
    print(rep / "index.html", "| missing:", missing)


if __name__ == "__main__":
    main()
