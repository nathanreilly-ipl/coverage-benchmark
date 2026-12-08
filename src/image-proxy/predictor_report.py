"""Charts and a page for predictor.py's results: ROOT/report/predictor.html.

.venv/bin/python src/image-proxy/predictor_report.py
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
import predictor as P  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
COLS = {"share10": "#9a9a94", "soft": "#2a78d6", "metric": "#eb6834", "metric_sens": "#1baf7a"}


def bars(ax, o, get, ylabel, ceiling=None, ylim=None):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6, axis="y")
    ax.set_axisbelow(True)
    embs, models = list(o["embeddings"]), list(o["models"])
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        vals = [get(o["results"][e][m]) for e in embs]
        xs = np.arange(len(embs)) + (k - (len(models) - 1) / 2) * w
        ax.bar(xs, vals, w * 0.92, color=COLS[m], label=o["models"][m])
        for x, v in zip(xs, vals):
            ax.text(x, v + (0.008 if v >= 0 else -0.03), f"{v:.2f}", ha="center", fontsize=7, color=INK)
    if ceiling is not None:
        ax.axhline(ceiling, color=INK2, lw=1, ls="--")
        ax.text(len(embs) - 0.5, ceiling + 0.01, f"ceiling {ceiling:.2f}", fontsize=8, color=INK2, ha="right")
    ax.set_xticks(range(len(embs)), [o["embeddings"][e] for e in embs])
    ax.set_ylabel(ylabel, color=INK2)
    if ylim:
        ax.set_ylim(*ylim)


def main():
    o = json.loads((P.OUT / "results.json").read_text())
    rep = P.B.ROOT / "report"
    img = rep / "img"
    img.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    bars(axes[0], o, lambda r: r["held_out"]["own"], "rank agreement per photo,\nleft-out category's own photos", ceiling=o["ceiling_own"], ylim=(0, max(0.9, o["ceiling_own"] + 0.1)))
    bars(axes[1], o, lambda r: r["table"]["off_diagonal"], "correlation with the proxy's table,\noff-diagonal cells", ylim=(0, 1.05))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, frameon=False, ncol=4, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(img / "pred_models.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    f = lambda x: f"{x:+.2f}" if x == x else "–"                                  # noqa: E731
    rows = ""
    for e, en in o["embeddings"].items():
        for m, mn in o["models"].items():
            r = o["results"][e][m]
            seen = r.get("seen_runs")
            rows += (f"<tr><td>{en}</td><td>{mn}</td><td>{f(r['held_out']['own'])}</td><td>{f(r['held_out']['all'])}</td><td>{f(r['held_out']['others'])}</td>"
                     f"<td>{f(seen['own']) if seen else '–'}</td><td>{f(r['table']['all'])}</td><td>{f(r['table']['off_diagonal'])}</td><td>{f(r['table']['never_trained'])}</td></tr>")
    un = P.OUT / "metric_unregularised.json"
    extra = ""
    if un.exists():
        u = json.loads(un.read_text())
        cells = "".join(f"<tr><td>{o['embeddings'][e]}</td><td>{v['seen_runs_fit_photos']:.2f}</td><td>{v['seen_runs_eval_photos']:.2f}</td><td>{v['held_out_own']:.2f}</td></tr>" for e, v in u["results"].items())
        extra = f"""<h2>Was the metric held back?</h2>
<p>The fitted metric above is pulled towards the embedding as it is. Without that pull, trained longer and faster
({u['settings']['steps']:,} steps, learning rate {u['settings']['lr']}), it fits the photos it was fitted on and gets worse on everything else.</p>
<table><tr><th>Embedding</th><th>Photos and runs it was fitted on</th><th>New photos, same runs</th><th>New photos, held-out run</th></tr>{cells}</table>
<p>Rank agreement per photo within the left-out category.</p>"""
    css = """body{font:15px/1.5 system-ui,sans-serif;max-width:1250px;margin:0 auto;padding:20px 16px;background:#fcfcfb;color:#0b0b0b}
h2{border-top:1px solid #e4e3de;padding-top:18px;margin-top:32px} img{max-width:100%;border-radius:4px}
table{border-collapse:collapse} td,th{padding:4px 9px;border-bottom:1px solid #e4e3de;font-size:13px;text-align:right}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left} p,li{color:#52514e;max-width:85ch}"""
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Predictor</title><style>{css}</style></head><body>
<h1>A predictor of the proxy's leave-out effects, trained on embeddings</h1>
<p>The predictor is a soft version of the benchmark's nearest-neighbour score with trainable parts: a temperature, a linear
metric on the embedding, and a per-photo sensitivity. It is fitted on {o['fit_photos']:,} test photos and nine leave-out runs,
and scored on the other {o['eval_photos']:,} photos of the tenth run, whose left-out category it never saw. Ten folds, four embeddings.</p>
<img src="img/pred_models.png">
<table><tr><th>Embedding</th><th>Model</th><th>Per photo: own category</th><th>Per photo: all</th><th>Per photo: others</th>
<th>Own category, runs it was fitted on</th><th>Table: all cells</th><th>Table: off-diagonal</th><th>Table: never-trained</th></tr>{rows}</table>
<p>Per-photo columns are rank correlations on evaluation photos of the held-out run; the ceiling for the own-category column is
about {o['ceiling_own']:.2f}. Table columns are correlations between the table assembled from the ten held-out rows and the proxy's
table on the same evaluation photos.</p>
{extra}
</body></html>"""
    (rep / "predictor.html").write_text(page)
    print(rep / "predictor.html")


if __name__ == "__main__":
    main()
